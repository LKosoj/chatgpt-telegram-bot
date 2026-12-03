from datetime import datetime
from typing import Dict, Optional, List
import asyncio
import os
import logging
import random

import httpx

from .plugin import Plugin


class MovieInfoPlugin(Plugin):
    """
    Плагин для поиска и анализа информации о фильмах
    """

    returns_untrusted_content = True
    MAX_REVIEWS_PER_MOVIE = 6
    MAX_REVIEW_CHARS = 500

    def __init__(self):
        # Загрузка API ключей из переменных окружения
        self.TMDB_API_KEY = os.getenv('TMDB_API_KEY')
        self.TMDB_BASE_URL = "https://api.themoviedb.org/3"

        # Словарь жанров TMDb
        self.GENRES = {
            28: "Боевик", 12: "Приключения", 16: "Анимация", 35: "Комедия",
            80: "Криминал", 99: "Документальный", 18: "Драма", 10751: "Семейный",
            14: "Фэнтези", 36: "История", 27: "Ужасы", 10402: "Музыка",
            9648: "Мистика", 10749: "Романтика", 878: "Научная фантастика",
            10770: "Телефильм", 53: "Триллер", 10752: "Военный", 37: "Вестерн"
        }

    def get_source_name(self) -> str:
        return 'Movie Information'

    def get_spec(self) -> List[Dict]:
        if not self.TMDB_API_KEY:
            return []
        genre_values = list(self.GENRES.values())
        return [
            {
                'name': 'get_new_movies',
                'description': (
                    'List newly-released movies from TMDb now_playing. Returns a raw flat list '
                    'of titles with release dates, genres and ratings — no ranking or commentary. '
                    'Use when the user asks "what is in cinemas / what new movies are out".'
                ),
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'genre': {
                            'type': 'string',
                            'description': 'Optional movie genre.',
                            'enum': genre_values,
                        },
                        'count': {
                            'type': 'integer',
                            'minimum': 1,
                            'maximum': 20,
                            'description': 'Number of movies to return.'
                        }
                    },
                    'required': [],
                },
            },
            {
                'name': 'get_movie_recommendations',
                'description': (
                    'Pick the best movies to watch from recent TMDb releases by analyzing critic '
                    'reviews and ratings with an LLM. Returns a ranked recommendation with '
                    'reasoning. Slower and more expensive than the raw new-movies listing — '
                    'use only when the user explicitly asks "what should I watch / recommend me '
                    'something".'
                ),
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'genre': {
                            'type': 'string',
                            'description': 'Optional movie genre.',
                            'enum': genre_values,
                        },
                        'count': {
                            'type': 'integer',
                            'minimum': 1,
                            'maximum': 20,
                            'description': 'Number of movies to analyze.'
                        }
                    },
                    'required': [],
                },
            }
        ]

    def _get_genre_id(self, genre_name: Optional[str] = None) -> Optional[int]:
        """
        Получает ID жанра по его названию
        """
        if not genre_name:
            return None

        # Приводим к нижнему регистру для нечувствительного поиска
        genre_name = genre_name.lower()

        # Ищем совпадение
        for genre_id, genre_title in self.GENRES.items():
            if genre_name == genre_title.lower():
                return genre_id

        return None

    def _sanitize_error(self, err: Exception) -> str:
        if isinstance(err, httpx.HTTPStatusError):
            status = err.response.status_code if err.response is not None else "unknown"
            return f"HTTP {status}"
        text = str(err)
        if self.TMDB_API_KEY:
            text = text.replace(self.TMDB_API_KEY, "[REDACTED]")
        return text

    async def _http_get_json(
        self,
        url: str,
        params: Dict,
        client: Optional[httpx.AsyncClient] = None,
    ) -> Dict:
        if client is not None:
            response = await client.get(url, params=params)
            response.raise_for_status()
            return response.json()

        async with httpx.AsyncClient(timeout=10.0) as local_client:
            response = await local_client.get(url, params=params)
            response.raise_for_status()
            return response.json()

    async def _get_new_movies(
        self,
        genre: Optional[str] = None,
        count: int = 20,
        client: Optional[httpx.AsyncClient] = None,
    ) -> List[Dict]:
        """
        Внутренний метод для получения новых фильмов
        """
        url = f"{self.TMDB_BASE_URL}/movie/now_playing"
        params = {
            "api_key": self.TMDB_API_KEY,
            "language": "ru-RU",
            "region": "RU"
        }

        try:
            payload = await self._http_get_json(url, params=params, client=client)
            movies = payload.get("results", [])

            # Фильтрация по жанру, если указан
            if genre:
                genre_id = self._get_genre_id(genre)
                if genre_id:
                    movies = [
                        movie for movie in movies
                        if any(genre_id == g for g in movie.get('genre_ids', []))
                    ]
            return movies[:count]

        except (httpx.HTTPError, ValueError) as e:
            logging.error("Ошибка при запросе данных: %s", self._sanitize_error(e))
            return []

    async def _get_movie_details(
        self,
        movie_id,
        client: Optional[httpx.AsyncClient] = None,
    ) -> Dict:
        """
        Получает подробную информацию о фильме
        """
        url = f"{self.TMDB_BASE_URL}/movie/{movie_id}"
        params = {"api_key": self.TMDB_API_KEY, "language": "ru-RU"}

        try:
            details = await self._http_get_json(url, params=params, client=client)

            # Форматируем дату выхода
            release_date = details.get('release_date', 'Дата не указана')
            try:
                parsed_date = datetime.strptime(release_date, '%Y-%m-%d')
                details['formatted_release_date'] = parsed_date.strftime('%d %B %Y')
            except (ValueError, TypeError):
                details['formatted_release_date'] = release_date

            return details
        except (httpx.HTTPError, ValueError) as e:
            logging.error("Ошибка при получении данных о фильме %s: %s", movie_id, self._sanitize_error(e))
            return {}

    async def _get_movie_reviews(
        self,
        movie_id,
        client: Optional[httpx.AsyncClient] = None,
    ) -> List[Dict]:
        """
        Получает отзывы о фильме
        """
        url = f"{self.TMDB_BASE_URL}/movie/{movie_id}/reviews"
        params = {"api_key": self.TMDB_API_KEY, "language": "ru-RU"}

        try:
            payload = await self._http_get_json(url, params=params, client=client)
            return payload.get("results", [])
        except (httpx.HTTPError, ValueError) as e:
            logging.error("Ошибка при получении отзывов для фильма %s: %s", movie_id, self._sanitize_error(e))
            return []

    async def _discover_movies(
        self,
        genre: Optional[str] = None,
        count: int = 20,
        client: Optional[httpx.AsyncClient] = None,
    ) -> List[Dict]:
        """
        Внутренний метод для расширенного поиска фильмов
        """
        url = f"{self.TMDB_BASE_URL}/discover/movie"
        sort_by_options = [
            'popularity.desc',
            'vote_count.desc',
            'revenue.desc'
        ]
        sort = random.choice(sort_by_options)
        page = random.randint(1, 15)
        # Получаем ID жанра, если указан
        genre_id = self._get_genre_id(genre) if genre else None

        params = {
            "api_key": self.TMDB_API_KEY,
            "language": "ru-RU",
            "page": page,
            "sort_by": sort,
            "include_adult": "false",
            "include_video": "false"
        }

        # Добавляем фильтр по жанру, если указан
        if genre_id:
            params["with_genres"] = genre_id

        try:
            payload = await self._http_get_json(url, params=params, client=client)
            movies = payload.get("results", [])

            return movies[:count]

        except (httpx.HTTPError, ValueError) as e:
            logging.error("Ошибка при запросе данных: %s", self._sanitize_error(e))
            return []

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        try:
            if function_name not in ('get_new_movies', 'get_movie_recommendations'):
                return {'error': 'Неизвестный метод'}

            if not self.TMDB_API_KEY:
                return {'error': 'TMDB_API_KEY не установлен'}

            if function_name == 'get_new_movies':
                genre = kwargs.get('genre')
                count = kwargs.get('count') or 20

                async with httpx.AsyncClient(timeout=10.0) as client:
                    movies = await self._get_new_movies(genre=genre, count=count, client=client)
                return {
                    'movies': movies,
                    'genre_filter': genre or 'Все жанры'
                }

            genre = kwargs.get('genre')
            count = kwargs.get('count') or 10

            async with httpx.AsyncClient(timeout=10.0) as client:
                new_movies, discovered_movies = await asyncio.gather(
                    self._get_new_movies(genre=genre, count=count, client=client),
                    self._discover_movies(genre=genre, count=count, client=client),
                )

                seen_ids = set()
                unique_movies = []
                for movie in [*new_movies, *discovered_movies]:
                    movie_id = movie.get('id')
                    if not movie_id or movie_id in seen_ids:
                        continue
                    seen_ids.add(movie_id)
                    unique_movies.append(movie)

                if not unique_movies:
                    return {
                        'recommendations': 'Не удалось найти фильмы для анализа.',
                        'analyzed_movies': [],
                        'genre_filter': genre or 'Все жанры',
                        'tokens_used': 0,
                    }

                semaphore = asyncio.Semaphore(5)

                async def _build_movie_entry(movie: Dict) -> Dict:
                    movie_id = movie['id']
                    async with semaphore:
                        details, reviews = await asyncio.gather(
                            self._get_movie_details(movie_id, client=client),
                            self._get_movie_reviews(movie_id, client=client),
                        )

                    details = details or {}
                    reviews = reviews or []

                    critic_reviews = "\n".join(
                        [
                            f"- {review.get('author', 'Аноним')}: "
                            f"{str(review.get('content', 'Нет текста'))[:self.MAX_REVIEW_CHARS]}"
                            for review in reviews[:self.MAX_REVIEWS_PER_MOVIE]
                        ]
                    ) if reviews else "Нет отзывов критиков."

                    genre_ids = movie.get('genre_ids', [])
                    genres = ", ".join([
                        self.GENRES.get(genre_id, str(genre_id))
                        for genre_id in genre_ids
                    ])

                    return {
                        "title": movie.get('title', 'Название неизвестно'),
                        "overview": details.get("overview", "Нет описания."),
                        "rating": details.get("vote_average", "Нет данных"),
                        "genres": genres,
                        "critic_reviews": critic_reviews,
                        "release_date": details.get('formatted_release_date', 'Дата не указана')
                    }

                movie_data = list(
                    await asyncio.gather(*(_build_movie_entry(movie) for movie in unique_movies))
                )

            movie_descriptions = "\n\n".join(
                [f"Название: {movie['title']}\nДата выхода: {movie['release_date']}\nОписание: {movie['overview']}\nРейтинг: {movie['rating']}\nЖанры: {movie['genres']}\nОтзывы критиков:\n{movie['critic_reviews']}"
                 for movie in movie_data]
            )
            logging.info("Подготовлено %d фильмов для анализа рекомендаций", len(movie_data))
            genre_info = f" в жанре {genre}" if genre else ""

            prompt = f"""
            У меня есть список фильмов{genre_info}. Проанализируй их описания, даты выхода, рейтинги, жанры и отзывы критиков и порекомендуй мне лучшие фильмы для просмотра.
            Вот список фильмов:

            {movie_descriptions}

            Пожалуйста, предложи свои рекомендации и объясни, почему ты выбрал именно эти фильмы.
            """

            try:
                target_id = kwargs.get('user_id')
                if target_id is None:
                    target_id = kwargs.get('chat_id')
                response, tokens = await helper.ask(prompt, target_id)

                return {
                    'recommendations': response,
                    'analyzed_movies': movie_data,
                    'genre_filter': genre or 'Все жанры',
                    'tokens_used': tokens
                }
            except Exception as e:
                logging.error(f"Ошибка при работе с OpenAI: {str(e)}")
                return {'error': f'Ошибка при работе с OpenAI: {str(e)}'}

        except Exception as e:
            sanitized = self._sanitize_error(e)
            logging.error("Непредвиденная ошибка: %s", sanitized)
            return {'error': f'Непредвиденная ошибка: {sanitized}'}
