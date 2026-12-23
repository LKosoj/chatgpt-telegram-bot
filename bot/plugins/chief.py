from typing import Any, Dict, List, Tuple, Optional
import os
import json
from jsonschema import validate, ValidationError
import logging
from .plugin import Plugin
import aiohttp
import asyncio
import time
import random

class ChiefPlugin(Plugin):
    """
    Плагин для создания рецептов и кулинарных рекомендаций с использованием API Edamam и OpenAI
    """

    returns_untrusted_content = True
    MAX_CACHE_ENTRIES = 128

    def __init__(self):
        self.edamam_app_id = os.getenv("EDAMAM_APP_ID")
        self.edamam_app_key = os.getenv("EDAMAM_APP_KEY")
        self.edamam_user_id = os.getenv("EDAMAM_APP_ID")
        self._init_schemas()
        self.session = None
        self._recipe_cache = {}
        self._cache_timeout = 180  # 3 минуты
        self._api_timeout = 30

    def _has_credentials(self) -> bool:
        return all([self.edamam_app_id, self.edamam_app_key, self.edamam_user_id])

    def get_source_name(self) -> str:
        return "Chief"

    def get_spec(self) -> List[Dict]:
        if not self._has_credentials():
            return []
        return [{
            "name": "get_recipe",
            "description": (
                "Search cooking recipes via the Edamam Recipe API by ingredients, cooking time, "
                "and dietary preferences, then enhance the top matches with LLM cooking tips, "
                "substitutions, and serving suggestions. Use when the user lists ingredients "
                "they have or asks for a recipe by description."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "User request describing the desired dish, ingredients, and constraints."
                    }
                },
                "required": ["query"]
            }
        },
        {
            "name": "plan_menu",
            "description": "Create a multi-day meal plan based on dietary preferences.",
            "parameters": {
                "type": "object",
                "properties": {
                    "days": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 14,
                        "description": "Number of days to plan."
                    },
                    "preferences": {
                        "type": "string",
                        "description": "Dietary preferences and restrictions."
                    }
                },
                "required": ["days", "preferences"]
            }
        }]

    def _init_schemas(self):
        self.query_schema = {
            "type": "object",
            "properties": {
                "ingredients": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1
                },
                "max_time": {
                    "type": "integer", 
                    "minimum": 1,
                    "maximum": 360
                },
                "meal_type": {
                    "type": "string",
                    "enum": ["breakfast", "lunch", "dinner", "dessert", "snack", "other"]
                },
                "dietary_restrictions": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["vegetarian", "vegan", "gluten-free", "dairy-free", "kosher", "halal"]
                    },
                    "minItems": 0
                }
            },
            "required": ["ingredients", "max_time", "meal_type", "dietary_restrictions"]
        }

        self.menu_plan_schema = {
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 14
                },
                "dietary_preferences": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["vegetarian", "vegan", "gluten-free", "dairy-free", "kosher", "halal", "low-carb", "low-fat"]
                    }
                },
                "excluded_ingredients": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "meal_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["breakfast", "lunch", "dinner", "dessert", "snack", "other"]
                    }
                }
            },
            "required": ["days", "dietary_preferences", "meal_types"]
        }

    def _sanitize_error(self, err: Exception) -> str:
        if isinstance(err, aiohttp.ClientResponseError):
            text = f"HTTP {err.status}: {err.message}"
        else:
            text = str(err)
        for secret in (self.edamam_app_id, self.edamam_app_key):
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return text

    async def _parse_with_retry(self, user_query: str, helper, user_id: int, retries=3) -> Tuple[Optional[Dict], int]:
        """Парсит запрос пользователя с несколькими попытками"""
        prompt = f"""Проанализируй запрос пользователя о приготовлении блюда и верни только JSON с такими полями:
        - ingredients: массив основных ингредиентов для поиска рецепта, на английском языке (поиск Edamam работает только по-английски)
        - max_time: примерное время приготовления в минутах (от 1 до 360)
        - meal_type: тип приема пищи (breakfast/lunch/dinner/dessert/snack/other)
        - dietary_restrictions: массив диетических ограничений (vegetarian/vegan/gluten-free/dairy-free/kosher/halal)

        Запрос пользователя: {user_query}
        """

        for attempt in range(retries):
            try:
                # Это классификация: результат парсится как JSON и пользователю не
                # показывается, поэтому берём дешёвую модель явно. Пустая LIGHT_MODEL
                # означает откат на основную модель внутри ask().
                response, tokens_used = await helper.ask(
                    prompt,
                    user_id,
                    "Анализ кулинарного запроса",
                    model=helper.config.get('light_model'),
                    json_mode=True,
                )

                # Пытаемся найти JSON в ответе
                import re
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group(0))
                    
                    # Если ingredients пустой, добавляем базовые ингредиенты
                    if not result.get('ingredients'):
                        result['ingredients'] = ["chicken", "vegetables"]  # базовые ингредиенты
                    
                    # Если max_time не указано, ставим 60 минут
                    if not result.get('max_time'):
                        result['max_time'] = 60
                    
                    # Если meal_type не указан, ставим other
                    if not result.get('meal_type'):
                        result['meal_type'] = "other"
                    
                    # Если dietary_restrictions не указаны, оставляем пустой массив
                    if not result.get('dietary_restrictions'):
                        result['dietary_restrictions'] = []
                    
                    validate(instance=result, schema=self.query_schema)
                    return result, tokens_used

            except (ValidationError, json.JSONDecodeError):
                if attempt == retries - 1:
                    raise
                continue

        return None, 0

    async def _ensure_session(self):
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=self._api_timeout)
            self.session = aiohttp.ClientSession(timeout=timeout)

    async def close_async(self) -> None:
        """Закрывает aiohttp-сессию, лениво созданную `_ensure_session()`.

        Без этого при остановке бота в логах видно предупреждение aiohttp
        "Unclosed client session" — сессия держит открытый TCP-сокет до сборки мусора.
        """
        session = getattr(self, "session", None)
        if session is None or session.closed:
            return
        try:
            await session.close()
        except Exception:
            logging.exception("Failed to close Chief aiohttp session")

    def _get_cache_key(self, params: Dict) -> str:
        """Генерирует ключ кэша на основе параметров запроса"""
        return json.dumps(sorted(params.items()))

    def _get_cached_recipes(self, cache_key: str) -> Optional[List]:
        """Получает рецепты из кэша если они есть и не устарели"""
        if cache_key in self._recipe_cache:
            cached_data = self._recipe_cache[cache_key]
            if time.time() - cached_data['timestamp'] < self._cache_timeout:
                return cached_data['recipes']
            del self._recipe_cache[cache_key]
        return None

    def _cache_recipes(self, cache_key: str, recipes: List):
        """Сохраняет рецепты в кэш с очисткой протухших записей и лимитом размера"""
        now = time.time()
        expired_keys = [
            key
            for key, entry in self._recipe_cache.items()
            if now - entry['timestamp'] >= self._cache_timeout
        ]
        for key in expired_keys:
            del self._recipe_cache[key]

        while (
            cache_key not in self._recipe_cache
            and len(self._recipe_cache) >= self.MAX_CACHE_ENTRIES
        ):
            oldest_key = min(
                self._recipe_cache,
                key=lambda k: self._recipe_cache[k]['timestamp'],
            )
            del self._recipe_cache[oldest_key]

        self._recipe_cache[cache_key] = {
            'recipes': recipes,
            'timestamp': now
        }

    async def _search_recipes(self, params: Dict) -> List:
        """Поиск рецептов с кэшированием и обработкой ошибок"""
        await self._ensure_session()
        
        # Проверяем кэш
        cache_key = self._get_cache_key(params)
        cached_recipes = self._get_cached_recipes(cache_key)
        if cached_recipes:
            logging.info("Using cached recipes")
            return cached_recipes

        base_url = "https://api.edamam.com/api/recipes/v2"

        raw_ingredients = params.get("ingredients") or []
        positive_ingredients: List[str] = []
        excluded_ingredients: List[str] = []
        for item in raw_ingredients:
            token = str(item).strip()
            if not token:
                continue
            if token.startswith("-"):
                excluded = token[1:].strip()
                if excluded:
                    excluded_ingredients.append(excluded)
            else:
                positive_ingredients.append(token)

        query_text = " ".join(positive_ingredients) if positive_ingredients else "healthy"

        query_params = {
            "type": "public",
            "app_id": self.edamam_app_id,
            "app_key": self.edamam_app_key,
            "q": query_text,
            "field": ["label", "url", "ingredientLines", "totalTime", "cuisineType", "image"],
            "random": "true"
        }

        if excluded_ingredients:
            query_params["excluded"] = excluded_ingredients

        # Добавляем время приготовления
        if params.get('max_time', 0) > 15:
            query_params["time"] = f"1-{params['max_time']}"

        # Добавляем тип приема пищи
        if params.get('meal_type') and params['meal_type'].lower() != "other":
            query_params["mealType"] = params['meal_type'].lower()

        # Объединяем диетические ограничения и фильтры здоровья без мутации входных списков
        health_values: List[str] = []
        dietary = params.get('dietary_restrictions')
        if dietary:
            if isinstance(dietary, str):
                health_values.append(dietary)
            else:
                health_values.extend(dietary)
        health_filters = params.get('health_filters')
        if health_filters:
            if isinstance(health_filters, str):
                health_values.append(health_filters)
            else:
                health_values.extend(health_filters)
        if health_values:
            query_params["health"] = list(dict.fromkeys(health_values))

        headers = {
            "Edamam-Account-User": self.edamam_user_id
        }

        safe_log_params = {
            k: v for k, v in query_params.items() if k not in ("app_id", "app_key")
        }
        logging.info("Searching recipes with params: %s", safe_log_params)
        request_timeout = aiohttp.ClientTimeout(total=self._api_timeout)

        async def _fetch(request_params: Dict) -> Dict:
            async with self.session.get(
                base_url,
                params=request_params,
                headers=headers,
                timeout=request_timeout,
            ) as response:
                response.raise_for_status()
                return await response.json()

        try:
            data = await _fetch(query_params)

            if not data.get('hits') and ("time" in query_params or "mealType" in query_params):
                logging.warning("No recipes found with original params, retrying without time and meal type")
                # Сначала ослабляем фильтры, но сохраняем ингредиенты из запроса
                relaxed_params = {
                    k: v for k, v in query_params.items() if k not in ("time", "mealType")
                }
                data = await _fetch(relaxed_params)

            recipes = data.get('hits', [])
            logging.info(f"Found {len(recipes)} recipes")
            
            # Кэшируем результаты
            self._cache_recipes(cache_key, recipes)
            return recipes
            
        except asyncio.TimeoutError as exc:
            logging.error("API request timed out")
            raise TimeoutError("Превышено время ожидания ответа от API") from exc
        except aiohttp.ClientError as e:
            logging.error("Error searching recipes: %s", self._sanitize_error(e))
            raise

    @staticmethod
    def _rank_by_ingredients(hits: List, ingredients: List[str]) -> List:
        """Оставляет рецепты, где есть хотя бы один продукт пользователя,
        и сортирует их по числу совпавших продуктов."""
        wanted = [
            [word for word in str(item).lower().split() if len(word) >= 3]
            for item in ingredients
            if str(item).strip() and not str(item).strip().startswith("-")
        ]
        wanted = [words for words in wanted if words]
        if not wanted:
            return hits

        scored = []
        for hit in hits:
            lines = (hit.get('recipe') or {}).get('ingredientLines') or []
            text = " ".join(str(line) for line in lines).lower()
            score = sum(1 for words in wanted if any(word in text for word in words))
            if score:
                scored.append((score, hit))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [hit for _, hit in scored]

    async def _enhance_recipe(self, recipe, user_query, helper, user_id):
        prompt = f"""Enhance recipe with:
        - Cooking tips
        - Ingredient substitutions
        - Serving suggestions
        
        Recipe: {recipe['label']}
        Ingredients: {', '.join(recipe['ingredientLines'])}
        Original query: {user_query}"""
        
        response, tokens_used = await helper.ask(
            prompt,
            user_id,
            "Enhance recipe with: - Cooking tips - Ingredient substitutions - Serving suggestions. Ответ выведи на русском языке! Это важно!!!"
        )
        
        return response, tokens_used

    def _format_output(self, recipes):
        output = ""
        for _idx, recipe in enumerate(recipes):
            r = f"""🍳 {recipe['title']}
⏱ Время приготовления: {recipe['time']} минут
🔗 {recipe['url']}
💡 {recipe['tips']}\n\n"""
            output += r
        
        return output

    async def _generate_daily_menu(self, preferences: Dict, helper, user_id: int) -> Tuple[Dict[str, str], int]:
        """Генерирует меню на один день с учетом предпочтений"""
        total_tokens_used = 0
        daily_menu = {}
        
        meal_queries = {
            'breakfast': 'Завтрак',
            'lunch': 'Обед',
            'dinner': 'Ужин',
            'dessert': 'Десерт',
            'snack': 'Перекус',
            'other': 'Другое'
        }

        # Создаем базовые параметры для всех запросов
        base_params: Dict[str, Any] = {
            'ingredients': [],  # Не предполагаем конкретные ингредиенты
            'max_time': 60,
            'dietary_restrictions': list(preferences.get('dietary_preferences', [])),
            'health_filters': list(preferences.get('health_filters', [])),
        }

        # Словарь для отслеживания использованных рецептов по типам приема пищи
        used_recipes = preferences.get('_used_recipes', {})
        if not used_recipes:
            preferences['_used_recipes'] = used_recipes

        for meal_type in preferences.get('meal_types', list(meal_queries.keys())):
            try:
                # Настраиваем параметры для конкретного приема пищи (копируем списки, чтобы не мутировать base_params)
                params = {
                    'ingredients': list(base_params['ingredients']),
                    'max_time': 30 if meal_type == 'breakfast' else 60,
                    'dietary_restrictions': list(base_params['dietary_restrictions']),
                    'health_filters': list(base_params['health_filters']),
                    'meal_type': meal_type,
                }

                # Исключаем нежелательные ингредиенты
                if preferences.get('excluded_ingredients'):
                    params['ingredients'].extend([f"-{ing}" for ing in preferences['excluded_ingredients']])

                # Поиск рецептов с повторными попытками
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        results = await self._search_recipes(params)
                        if results:
                            # Инициализируем список использованных рецептов для данного типа приема пищи
                            if meal_type not in used_recipes:
                                used_recipes[meal_type] = set()

                            # Фильтруем результаты, исключая уже использованные рецепты
                            available_recipes = [r for r in results if r['recipe']['url'] not in used_recipes[meal_type]]
                            
                            # Если все рецепты использованы, очищаем список и используем все рецепты снова
                            if not available_recipes:
                                used_recipes[meal_type].clear()
                                available_recipes = results

                            # Выбираем случайный рецепт из доступных
                            recipe = random.choice(available_recipes)['recipe']
                            
                            # Добавляем URL рецепта в список использованных
                            used_recipes[meal_type].add(recipe['url'])

                            tips, tokens = await self._enhance_recipe(recipe, meal_queries[meal_type], helper, user_id)
                            total_tokens_used += tokens
                            
                            daily_menu[meal_type] = f"🍽 {recipe['label']}\n⏱ {recipe.get('totalTime', 'N/A')} минут\n🔗 {recipe['url']}\n💡 {tips}"
                            break
                    except (TimeoutError, aiohttp.ClientError) as e:
                        if attempt == max_retries - 1:
                            logging.error(
                                "Failed to get recipe for %s after %d attempts: %s",
                                meal_type,
                                max_retries,
                                self._sanitize_error(e),
                            )
                            daily_menu[meal_type] = f"⚠️ Не удалось получить рецепт для {meal_queries[meal_type]}"
                        else:
                            await asyncio.sleep(1)  # Пауза перед повторной попыткой
                            continue

            except Exception as e:
                logging.error("Error generating menu for %s: %s", meal_type, self._sanitize_error(e))
                daily_menu[meal_type] = f"⚠️ Не удалось получить рецепт для {meal_queries[meal_type]}"

        return daily_menu, total_tokens_used

    async def _parse_menu_preferences(self, preferences_str: str, helper, user_id: int, days: int = 7) -> Tuple[Dict, int]:
        """Парсит строку предпочтений в структурированный формат"""
        prompt = f"""Проанализируй предпочтения пользователя для составления меню и верни только JSON с полями:
        - dietary_preferences: массив диетических предпочтений (vegetarian, vegan, gluten-free, dairy-free, kosher, halal, low-carb, low-fat)
        - excluded_ingredients: массив исключаемых ингредиентов
        - meal_types: массив приемов пищи (breakfast, lunch, dinner)
        - health_filters: массив фильтров здоровья (alcohol-free, immuno-supportive, sugar-conscious, pork-free, red-meat-free)

        Анализируй предпочтения на основе запроса пользователя, не добавляй автоматически никаких фильтров.
        Предпочтения пользователя: {preferences_str}
        """
        
        # Та же классификация, что и в _parse_with_retry: разбор предпочтений в JSON.
        response, tokens_used = await helper.ask(
            prompt,
            user_id,
            "Анализ предпочтений для меню",
            model=helper.config.get('light_model'),
            json_mode=True,
        )
        
        try:
            # Извлекаем JSON из ответа
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                preferences = json.loads(json_match.group(0))
                
                # Добавляем days к preferences перед валидацией
                preferences['days'] = days
                
                # Убираем дубликаты из фильтров
                if 'health_filters' in preferences:
                    preferences['health_filters'] = list(set(preferences['health_filters']))
                if 'dietary_preferences' in preferences:
                    preferences['dietary_preferences'] = list(set(preferences['dietary_preferences']))
                
                validate(instance=preferences, schema=self.menu_plan_schema)
                return preferences, tokens_used
            else:
                logging.error("Error parsing menu preferences: no JSON object found in response")
                raise ValueError("Не удалось разобрать предпочтения. Пожалуйста, уточните ваши пожелания.")
        except (json.JSONDecodeError, ValidationError) as e:
            logging.error(f"Error parsing menu preferences: {str(e)}")
            raise ValueError("Не удалось разобрать предпочтения. Пожалуйста, уточните ваши пожелания.") from e

    def _format_menu_plan(self, menu_plan: Dict[int, Dict[str, str]]) -> str:
        """Форматирует план меню в читаемый текст"""
        output = "📋 План меню:\n\n"
        
        for day, meals in menu_plan.items():
            output += f"📅 День {day}:\n"
            for meal_type, recipe in meals.items():
                meal_emoji = {
                    'breakfast': '🍳',
                    'lunch': '🍲',
                    'dinner': '🍽',
                    'dessert': '🍰',
                    'snack': '🥨',
                    'other': '🍴'
                }.get(meal_type, '🍴')
                
                meal_type_ru = {
                    'breakfast': 'Завтрак',
                    'lunch': 'Обед',
                    'dinner': 'Ужин',
                    'dessert': 'Десерт',
                    'snack': 'Перекус',
                    'other': 'Другое'
                }.get(meal_type, meal_type.capitalize())
                
                output += f"{meal_emoji} {meal_type_ru}:\n{recipe}\n\n"
        
        return output

    async def execute(self, function_name: str, helper, **kwargs) -> Dict:
        try:
            if function_name not in ("get_recipe", "plan_menu"):
                return {"error": f"Unknown function: {function_name}"}

            if not self._has_credentials():
                return {"error": "Edamam credentials not set (EDAMAM_APP_ID and EDAMAM_APP_KEY required)"}

            if function_name == "get_recipe":
                user_query = kwargs.get('query', '')
                user_id = kwargs.get('user_id', 0)
                total_tokens_used = 0   
                # Parse and validate query
                params, tokens_used = await self._parse_with_retry(user_query, helper, user_id)
                total_tokens_used += tokens_used
                
                if not params:
                    return {"result": "Не удалось разобрать запрос. Пожалуйста, уточните ваши пожелания."}
                
                # Search recipes
                results = await self._search_recipes(params)
                results = self._rank_by_ingredients(results, params.get('ingredients') or [])
                
                if not results:
                    # Ничего не отправляем в чат сам — модель ответит пользователю своими словами
                    return {
                        "result": (
                            "В базе Edamam не нашлось рецептов с продуктами пользователя. "
                            "Ответь пользователю сам: предложи блюдо из его продуктов."
                        )
                    }
                
                # Process and enhance results in parallel
                top_recipes = [hit['recipe'] for hit in results[:3]]
                enhanced_pairs = await asyncio.gather(
                    *(self._enhance_recipe(recipe, user_query, helper, user_id) for recipe in top_recipes)
                )
                enhanced = []
                for recipe, (tips, tokens) in zip(top_recipes, enhanced_pairs, strict=True):
                    total_tokens_used += tokens
                    enhanced.append({
                        'title': recipe['label'],
                        'time': recipe.get('totalTime', 'N/A'),
                        'url': recipe['url'],
                        'image': recipe.get('image'),
                        'tips': tips
                    })
                
                result = self._format_output(enhanced)
                text_result = {
                    "kind": "text",
                    "format": "markdown",
                    "value": result,
                }
                # Фото блюд отправляем перед текстом; длинный текст уйдёт HTML-файлом
                photos = [
                    {
                        "kind": "photo",
                        "format": "url",
                        "value": item['image'],
                        "optional": True,
                        "caption": f"🍳 {item['title']}",
                    }
                    for item in enhanced
                    if item['image']
                ]
                if not photos:
                    return {"direct_result": text_result}
                return {
                    "direct_result": {
                        "kind": "final",
                        "format": "mixed",
                        "artifacts": photos,
                        "text": result,
                    }
                }
            
            elif function_name == "plan_menu":
                days = kwargs.get('days', 7)
                preferences_str = kwargs.get('preferences', '')
                user_id = kwargs.get('user_id', 0)
                total_tokens_used = 0

                # Парсим предпочтения, передавая days
                preferences, tokens_used = await self._parse_menu_preferences(preferences_str, helper, user_id, days)
                total_tokens_used += tokens_used

                # Генерируем меню на каждый день
                menu_plan = {}
                for day in range(1, days + 1):
                    daily_menu, tokens_used = await self._generate_daily_menu(preferences, helper, user_id)
                    total_tokens_used += tokens_used
                    menu_plan[day] = daily_menu

                # Форматируем результат
                result = self._format_menu_plan(menu_plan)
                return {
                    "direct_result": {
                        "kind": "text",
                        "format": "markdown",
                        "value": result,
                    },
                    "tokens_used": total_tokens_used
                }

            return {"error": f"Unknown function: {function_name}"}
        except Exception as e:
            return {"error": self.t("chief_request_error", error=self._sanitize_error(e))}
