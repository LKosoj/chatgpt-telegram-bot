# Глава 4: Провайдеры ИИ и шлюз LLM

В предыдущей главе — [Состояние диалогов и контекст](03_состояние_диалогов_и_контекст.md) — мы разобрались, как бот хранит историю каждого чата: как картотека с одной карточкой на клиента, где старые записи сжимаются в архив. Теперь мы знаем, *откуда* берётся контекст диалога. Но остался главный вопрос: **а кто, собственно, отвечает пользователю?** Как именно текст из карточки превращается в ответ модели?

Этим занимается слой, которому посвящена эта глава: **провайдеры ИИ и шлюз LLM**.

---

## Зачем нужен этот слой? История одного переключения

Предьте простую ситуацию. Ваш бот работает на моделях OpenAI, и всё хорошо. Но однажды вы решаете:

1. **Попробовать локальную модель** через Ollama (у неё похожий, «OpenAI-совместимый» API) — чтобы не платить и не зависеть от интернета.
2. **Запускать тесты без сети** — чтобы проверки не тратили реальные деньги на API и не падали от того, что «сервер временно недоступен».

Без специального слоя пришлось бы переписывать [Ядро чата и цикл ответа](02_ядро_чата_и_цикл_ответа.md) под каждую модель: где-то один формат ошибок, где-то другой, где-то потоковая передача устроена иначе...

С этим слоем всё меняется. Представьте **переходник для розеток**: у вашего прибора (ядра чата) одна вилка, а розетки в разных странах — разные. Переходник решает проблему: прибор не меняется, меняется только переходник.

- **Вилка** — это общий интерфейс `AIProvider`.
- **Розетки** — это конкретные провайдеры: настоящий (OpenAI-совместимый) и фейковый (для тестов).
- А ещё есть отдельный **«справочный стол»** — клиент `LLMGatewayClient` — куда ходят за вещами, которые не похожи на обычный чат: веб-поиском, картинками, быстрыми решениями.

Наш сценарий на эту главу: **научиться подключать любую модель одной заменой провайдера и тестировать весь бот вообще без интернета**. Поехали.

---

## Карта слоя: где что лежит

```mermaid
flowchart TD
    A["Ядро чата (глава 2)"] --> I["Интерфейс AIProvider — «вилка»"]
    I --> O["OpenAICompatibleProvider — переходник"]
    I --> F["FakeAIProvider — учебная розетка"]
    O --> S["OpenAI SDK"]
    S --> M1["OpenAI"]
    S --> M2["Ollama / любая OpenAI-совместимая модель"]
    O --> G["LLMGatewayClient"]
    G --> W["Веб-поиск, картинки, решения"]
```

И краткая шпаргалка по файлам:

| Файл | Что там живёт |
|---|---|
| `bot/ai_provider.py` | Контракт (интерфейс), запрос/ответ, ошибки, сборка ответа |
| `bot/ai_providers/openai_compatible.py` | Настоящий адаптер под OpenAI-совместимые API |
| `bot/ai_providers/fake.py` | Фейковый провайдер для тестов |
| `bot/llm_gateway_client.py` | HTTP-клиент шлюза LLMGateway |
| `bot/model_constants.py` | Имена моделей-константы |
| `bot/model_utilities.py` | Тонкий слой для «быстрых поручений» модели |

Разберём каждую часть по очереди.

---

## Шаг 1. Контракт: интерфейс `AIProvider`

Главный трюк — это **список обещаний**. Ядро чата говорит: «Мне не важно, кто ты. Важно, что у тебя есть вот такие методы». В Python для этого используется `Protocol` — если у объекта есть нужные методы, он автоматически «подходит», даже если ничего не наследует.

Вот контракт из файла `bot/ai_provider.py` (чуть упрощено):

```python
class AIProvider(Protocol):
    def stream_response(self, request) -> AsyncIterator[AIEvent]: ...
    async def generate_image(self, **kwargs) -> Any: ...
    async def edit_image(self, **kwargs) -> Any: ...
    async def speech(self, **kwargs) -> Any: ...
    async def transcribe(self, **kwargs) -> Any: ...
    async def list_models(self) -> Any: ...
    # (упрощено: есть ещё list_voices — список голосов)
```

Что здесь происходит:

- `stream_response` — главный метод: принимает запрос и отдаёт **поток событий** (о них чуть позже).
- `generate_image`, `edit_image` — генерация и редактирование картинок.
- `speech`, `transcribe` — озвучка текста и распознавание речи.
- `list_models` — список доступных моделей.

Ядро чата знает только этот список. Какая модель за ним стоит — OpenAI, Ollama или вообще заглушка — ядро не знает и не хочет знать.

---

## Шаг 2. Единый «бланк заказа»: запрос и ответ

Чтобы ядро и провайдер говорили на одном языке, нужен стандартный бланк заказа. Это `AIProviderRequest`:

```python
@dataclass(frozen=True, slots=True)
class AIProviderRequest:
    model: str                                   # имя модели, напр. "gpt-4o"
    messages: tuple[Mapping[str, Any], ...]      # история сообщений
    stream: bool = False                         # потоковый режим?
    tools: Any | None = None                     # доступные инструменты
    temperature: float | None = None             # «температура» ответа
    max_tokens: int | None = None                # лимит длины ответа
```

Два незнакомых слова для новичка:

- `frozen=True` — «замороженный» объект: после создания поля менять нельзя. Это защита от случайных изменений запроса по пути.
- `slots=True` — просто экономия памяти, можно не думать об этом.

А вот так создаётся запрос на практике:

```python
request = AIProviderRequest(
    model="gpt-4o",
    messages=({"role": "user", "content": "Привет!"},),
    stream=True,   # хотим получать ответ кусочками
)
```

Обратите внимание: `messages` — это как раз та история диалога, которую мы построили в главе про состояние чатов.

Когда ответ собран, он превращается в `AIProviderResponse` — стандартный «итоговый пакет»:

```python
@dataclass(frozen=True, slots=True)
class AIProviderResponse:
    text: str = ""                               # готовый текст ответа
    tool_calls: tuple[AIToolCall, ...] = ()      # что модель хочет вызвать
    usage: AIUsage | None = None                 # сколько токенов потрачено
    finish_reason: str | None = None             # почему ответ закончился
    errors: tuple[AIProviderError, ...] = ()     # ошибки, если были
```

Здесь важно поле `tool_calls`: если модель решила вызвать инструмент (например, поиск в интернете — подробности в главе [Менеджер плагинов и маршрутизация инструментов](07_менеджер_плагинов_и_маршрутизация_инструментов.md)), это будет лежать здесь. А `usage` — расход токенов — потом попадёт в учёт расходов из главы [Учёт расходов, логи и наблюдаемость](16_учёт_расходов__логи_и_наблюдаемость.md).

---

## Шаг 3. Единый язык ошибок

Разные API сообщают об ошибках по-разному. Слой провайдеров переводит их на один язык — иерархию исключений из `bot/ai_provider.py`:

```python
class ProviderError(Exception): ...
class ProviderRateLimitError(ProviderError): ...   # лимит запросов исчерпан
class ProviderBadRequestError(ProviderError): ...  # запрос отклонён (4xx)
class ProviderStreamError(ProviderError): ...      # сбой посреди потока
```

Это как единый список «извинений» на всех языках: вместо «провайдер что-то сказал на своём диалекте» остальной код ловит понятные типы: «превышен лимит», «плохой запрос», «оборвался поток».

---

## Шаг 4. Язык событий: что течёт по «проводу»

Модель отвечает не сразу целиком, а **кусочками** — как речь по слогам. Поэтому `stream_response` отдаёт не готовый текст, а поток **событий**:

| Событие | Что означает |
|---|---|
| `AITextDelta` | кусочек текста ответа («При-», «вет!») |
| `AIThinkingDelta` | кусочек «размышлений» модели (если модель их показывает) |
| `AIToolCallReceived` | модель просит вызвать инструмент |
| `AIResponseEnd` | ответ завершён: итоговое сообщение + расход токенов |
| `AIProviderError` | что-то пошло не так |

Зачем такие сложности? Потому что разные потребители хотят разного:

- [Потоковая отправка в Telegram](05_потоковая_отправка_в_telegram.md) (следующая глава) ловит каждый `AITextDelta` и сразу дописывает текст в сообщение — пользователь видит ответ «набирающимся».
- А тому, кому нужен просто готовый текст, события удобно **склеить в одно целое**. Для этого и существует сборщик.

---

## Шаг 5. Сборка целого ответа: `collect_ai_response`

Вот упрощённая версия сборщика из `bot/ai_provider.py`:

```python
async def collect_ai_response(events) -> AIProviderResponse:
    text_parts, tool_calls = [], []
    async for event in events:                    # читаем события по одному
        if isinstance(event, AITextDelta):        # кусочек текста
            text_parts.append(event.delta)
        elif isinstance(event, AIToolCallReceived):  # вызов инструмента
            tool_calls.append(event.tool_call)
    # ...здесь ещё обработка AIResponseEnd и ошибок (упрощено)
    return AIProviderResponse(text="".join(text_parts), tool_calls=tuple(tool_calls))
```

Как это работает, шаг за шагом:

1. Берём события по одному из потока.
2. Кусочки текста складываем в список `text_parts`.
3. Вызовы инструментов — в список `tool_calls`.
4. В конце склеиваем всё в один аккуратный `AIProviderResponse`.

(В настоящем коде ещё запоминается `usage` и `finish_reason` из `AIResponseEnd`, а ошибки собираются отдельно — но идея именно такая.)

Вся картина целиком:

```mermaid
sequenceDiagram
    participant Ядро as Ядро чата
    participant Пров as Провайдер
    participant Модель as Модель (API)
    participant Сбор as Сборка ответа

    Ядро->>Пров: stream_response(запрос)
    Пров->>Модель: запрос с stream=True
    Модель-->>Пров: кусочек текста №1
    Пров-->>Сбор: событие AITextDelta("При")
    Модель-->>Пров: кусочек текста №2
    Пров-->>Сбор: событие AITextDelta("вет!")
    Модель-->>Пров: конец ответа
    Пров-->>Сбор: AIResponseEnd (итог + токены)
    Сбор-->>Ядро: готовый AIProviderResponse
```

---

## Шаг 6. Настоящий переходник: `OpenAICompatibleProvider`

Теперь посмотрим на «переходник» из файла `bot/ai_providers/openai_compatible.py`.

### Создание клиента

Сначала — сборка клиента OpenAI SDK. Забавная деталь в комментарии: эта функция «переехала» сюда из старого класса-помощника почти без изменений:

```python
def build_openai_client(config, http_client, timeout=300.0, max_retries=3):
    kwargs = {"api_key": config["api_key"], "http_client": http_client,
              "timeout": timeout, "max_retries": max_retries}
    if config.get("openai_base"):          # нестандартный адрес?
        kwargs["base_url"] = config["openai_base"]   # напр., Ollama
    return openai.AsyncOpenAI(**kwargs)
```

Обратите внимание на две вещи:

- `max_retries=3` — **SDK сам повторяет запрос при сбое**. Поэтому сам провайдер повторами не занимается (это важно запомнить: слой повторов ровно один).
- `openai_base` — вот она, магия переходника: поменяйте адрес — и вместо OpenAI отвечает любая совместимая модель.

### Перевод ошибок

Чтобы наружу не утекали ошибки конкретного SDK, их переводят на наш единый язык:

```python
def _translate(exc: Exception) -> Exception:
    if isinstance(exc, openai.RateLimitError):
        return ProviderRateLimitError(str(exc))
    if isinstance(exc, openai.BadRequestError):
        return ProviderBadRequestError(str(exc))
    if isinstance(exc, openai.APIError):
        return ProviderError(str(exc))
    return exc
```

Это буквально «переводчик извинений»: любая ошибка `openai.*` становится нашей `Provider*Error`. Остальной код бота никогда не ловит `openai.*` напрямую.

### Главный метод

А вот сердце адаптера — `stream_response` (упрощённо):

```python
async def stream_response(self, request) -> AsyncIterator[AIEvent]:
    yield AIResponseStart(model=request.model, provider=self.provider_name)
    response = await self.create_response(request)   # вызов SDK
    if request.stream:                               # кусочками?
        async for event in _streaming_events(response):
            yield event
```

Первым делом провайдер анонсирует себя событием `AIResponseStart` («привет, отвечает модель такая-то»), а затем либо пересчитывает поток в события, либо разбирает цельный ответ.

### Как кусочки превращаются в события

Особенно хитро устроены **вызовы инструментов в потоке**: имя инструмента и его аргументы приходят по кусочкам, как фраза по слогам. Их склеивает маленький «сборщик» `OpenAIStreamEventRecorder`:

```python
def record_chunk(self, chunk) -> tuple[AIEvent, ...]:
    self.finish_reason = stream_chunk_finish_reason(chunk) or self.finish_reason
    content = stream_chunk_text_delta(chunk)      # кусочек текста
    if content:
        self.content_parts.append(content)
        return (AITextDelta(content),)           # сразу отдаём событие
    return ()
```

(Упрощено: в настоящем коде здесь ещё обрабатываются «размышления» и кусочки вызовов инструментов — они накапливаются по номеру `index`.)

А когда поток закончился, сборщик выдаёт финальные события:

```python
def final_events(self):
    tool_calls = self.tool_calls()          # склеенные вызовы инструментов
    events = [AIToolCallReceived(tc) for tc in tool_calls]
    events.append(AIResponseEnd(             # финальное событие
        message=AIMessage(role="assistant", content="".join(self.content_parts)),
        usage=self.usage,
    ))
    return tuple(events)
```

Сначала — «модель просит такие-то инструменты», затем — «ответ закончен, вот итог и расход токенов».

---

## Шаг 7. Учебная розетка: `FakeAIProvider`

А теперь — герой тестов. `FakeAIProvider` из `bot/ai_providers/fake.py` — это **муляж розетки**: выглядит как настоящий провайдер, но ничего никуда не отправляет, а выдаёт заранее подготовленные ответы.

Как он «отвечает» текстом:

```python
def queue_text(self, content: str) -> None:
    self.queue_events((
        AITextDelta(content),
        AIResponseEnd(message=AIMessage(role="assistant", content=content)),
    ))
```

Логика простая: «когда тебя попросят ответить — выдай кусок текста и объявь конец ответа». Ответы ставятся в очередь, как билеты в кассе: первый запрос — первый ответ.

Как выглядит тест целиком:

```python
provider = FakeAIProvider.text("Привет! Чем помочь?")
request = AIProviderRequest(model="тест", messages=())

async for event in provider.stream_response(request):
    print(type(event).__name__)
```

Вывод (мгновенный, без интернета и бесплатно):

```
AITextDelta
AIResponseEnd
```

А если нужен готовый текст — просто прогоняем через сборщик:

```python
response = await collect_ai_response(provider.stream_response(request))
print(response.text)   # Привет! Чем помочь?
```

У фейкового провайдера есть и полезные мелочи для тестов: он запоминает все пришедшие запросы (`provider.requests`), умеет выдавать заготовленные картинки и речь, а метод `assert_no_pending_events()` ругнётся, если тест забыл «выдать» какой-то из заготовленных ответов — так ловят потерянные вызовы.

**Именно благодаря ему** весь бот можно тестировать без единого реального запроса к модели.

---

## Шаг 8. Отдельный справочный стол: `LLMGatewayClient`

Некоторые задачи не похожи на «чат с моделью»: веб-поиск, чтение страницы, глубокое исследование, редактирование картинок, быстрые решения «да/нет». Для них есть отдельный клиент к сервису LLMGateway — файл `bot/llm_gateway_client.py`.

Создаётся клиент так:

```python
client = LLMGatewayClient(
    base_url="https://gateway.example.com/v1",
    api_key="sk-ваш-ключ",
)
```

### У каждой задачи — своё терпение

Одна из самых мудрых деталей клиента: **разные таймауты для разных задач**. Быстрое решение «да/нет» не стоит ждать полчаса, а глубокое исследование интернета — наоборот, требует времени:

```python
DEFAULT_ENDPOINT_TIMEOUTS: dict[str, float] = {
    "default": 120.0,           # обычный запрос
    "decisions": 8.0,           # быстрое «да/нет» — ждать недолго
    "web_search": 90.0,         # поиск в интернете
    "web_deep_research": math.inf,  # глубокое исследование — без предела ожидания
    "image_edit": 300.0,        # редактирование картинки
}
```

### Вежливые повторы

Если сеть моргнула или сервер устал, клиент не сдаётся сразу, а **пробует ещё раз** — но вежливо (упрощённо):

```python
async def _request(self, method, url, **kwargs):
    for attempt in range(self.max_retries + 1):
        try:
            return await getattr(self._client, method)(url, **kwargs)
        except httpx.TransportError:
            if attempt < self.max_retries:     # попытки ещё остались?
                await asyncio.sleep(self._retry_delay(attempt))
                continue                        # пробуем ещё раз
            raise LLMGatewayError("Запрос к шлюзу не удался")
```

А сколько ждать между попытками? Тут два правила:

```python
def _retry_delay(self, attempt, response=None):
    # сервер мог сам сказать, сколько ждать (заголовок Retry-After)
    retry_after = _parse_retry_after(getattr(response, "headers", None))
    if retry_after is not None:
        return retry_after
    # иначе — экспоненциальная пауза: 0.5с, 1с, 2с... но не больше 8с
    return min(self.retry_base_delay * (2 ** attempt), self.retry_max_delay)
```

Как вежливый гость: если хозяин сказал «подождите 5 минут» — ждём ровно 5 минут. Не сказал — стучим снова через полсекунды, потом через секунду, потом через две, но не наглеем дольше 8 секунд. (В настоящем коде повторы также делаются при статусах 429 и 5xx — мы это упростили.)

### Что умеет справочный стол

Методы-обёртки очень похожи друг на друга. Например, веб-поиск:

```python
async def web_search(self, query, *, max_results=5, language="ru"):
    return await self.post_json(
        "/web/search",
        {"model": LLMGATEWAY_WEB_SEARCH_MODEL,
         "query": query, "max_results": max_results, "language": language},
        timeout=self._endpoint_timeout("web_search"),   # до 90 секунд
    )
```

На вход — поисковый запрос, на выходе — словарь с результатами поиска (заголовки, ссылки, тексты). Дальше этими результатами пользуется глава [Веб-поиск и исследование](11_веб_поиск_и_исследование.md).

Или быстрые решения — «мини-вопросы» к модели с жёстким таймаутом:

```python
async def decisions(self, state, questions, *, model=None):
    return await self.post_json(
        "/decisions",
        {"model": model or LLMGATEWAY_DECISIONS_MODEL,
         "state": state, "questions": questions},
        timeout=self._endpoint_timeout("decisions"),   # всего 8 секунд
    )
```

Всего клиент умеет: `web_search`, `web_read` (прочитать страницу), `web_research` и `web_deep_research` (исследования), `decisions`, `image_edit` и `image_edit_file`, `audio_voices`.

### Порядок в картинках

Результаты редактирования картинок иногда приходят как base64-данные. Клиент аккуратно сохраняет их во временную папку и следит за порядком:

```python
DEFAULT_IMAGE_TTL_SECONDS = 3600.0   # картинка живёт не больше часа
DEFAULT_IMAGE_MAX_FILES = 100        # и в папке не больше 100 файлов
```

Как дворник: старые файлы старше часа выносит, а если файлов больше сотни — убирает самые старые. Ни одна временная картинка не живёт вечно.

---

## Шаг 9. Быстрые поручения: `ModelUtilities`

Последний штрих — файл `bot/model_utilities.py`. Кроме «больших» диалогов, боту постоянно нужны **мелкие одноразовые вопросы** к модели: придумать название сессии, классифицировать сообщение, сжать историю (то самое сжатие из [главы 3](03_состояние_диалогов_и_контекст.md)!).

Для них есть тонкий слой `ModelUtilities` с общим методом `one_shot`:

```python
async def one_shot(self, *, kind, messages, timeout_seconds, ...):
    try:
        return await asyncio.wait_for(      # ждём не дольше таймаута
            self._helper.chat_completion(kind=kind, messages=messages, ...),
            timeout=timeout_seconds,
        )
    except Exception:
        return None    # ошибка? тихо вернём None, бот продолжит работу
```

Философия простая: **мелкое поручение не должно ронять бота**. Не получилось придумать название сессии — ну и ладно, вернём `None` и пойдём дальше.

На основе `one_shot` построены:

- `classify_json` — классификация с ответом в формате JSON;
- `generate_title` — придумать заголовок диалога (возвращает текст и число потраченных токенов);
- `summarize_window` — сжать историю. Единственный **капризный** метод: он ошибки *не глотает*, а пробрасывает дальше, потому что вызывающий код по этой ошибке решает: «сжать не вышло — тогда просто обрежем старые сообщения».

А имена моделей для этих задач — в файле `bot/model_constants.py`:

```python
LLMGATEWAY_HIGH_MODEL = "llmgateway/high"            # мощная модель
LLMGATEWAY_LIGHT_MODEL = "llmgateway/light_model"    # лёгкая и дешёвая
LLMGATEWAY_BIG_CONTEXT_MODEL = "llmgateway/big_context"  # большой контекст
LLMGATEWAY_WEB_SEARCH_MODEL = "llmgateway/web-search"
LLMGATEWAY_DECISIONS_MODEL = "llmgateway/decision"
```

Константы вместо «магических строк» в коде: захотели сменить модель поиска — поменяли одну строчку.

---

## Решаем наш сценарий

Вспомним, с чего начали. Что даёт нам этот слой?

**Хотим локальную модель вместо OpenAI?** Меняем адрес в конфиге:

```python
config = {"api_key": "ollama", "openai_base": "http://localhost:11434/v1"}
client = build_openai_client(config, http_client=httpx.AsyncClient())
provider = OpenAICompatibleProvider(raw_chat_completion(lambda: client))
# ядро чата не изменилось ни на строчку!
```

**Хотим тест без интернета?** Подсовываем фейковый провайдер:

```python
provider = FakeAIProvider.text("Тестовый ответ")
# весь конвейер: запрос → события → collect_ai_response — работает как обычно
```

**Нужен веб-поиск или картинка?** Идём за справочный стол:

```python
result = await gateway_client.web_search("новости Python")
# на выходе — словарь с результатами поиска
```

Одна «вилка» — любые «розетки».

---

## Итоги

Что мы узнали в этой главе:

- **Интерфейс `AIProvider`** — это контракт-«вилка»: ядру чата всё равно, какая модель за ним стоит.
- **`AIProviderRequest` и `AIProviderResponse`** — единый «бланк заказа» и стандартный пакет ответа.
- Провайдер отдаёт ответ **потоком событий** (`AITextDelta`, `AIToolCallReceived`, `AIResponseEnd`), а `collect_ai_response` при необходимости склеивает их в цельный ответ.
- **`OpenAICompatibleProvider`** — переходник к любому OpenAI-совместимому API, с переводом ошибок на единый язык.
- **`FakeAIProvider`** — учебная розетка: тесты без сети, мгновенные и бесплатные.
- **`LLMGatewayClient`** — справочный стол для поиска, картинок и решений, с индивидуальными таймаутами и вежливыми повторами.
- **`ModelUtilities`** — быстрые одноразовые поручения, которые не роняют бот при неудаче.

Теперь мы знаем, *откуда* берётся ответ модели и в каком виде он поступает — потоком событий. Но пользователь Telegram пока ничего не видит! Как превратить кусочки текста в «набирающееся» сообщение в чате — тема следующей главы: [Потоковая отправка в Telegram](05_потоковая_отправка_в_telegram.md).

---

Generated by PocketFlow Codebase Tutorial