# show_me_diagrams.py
#Этот плагин добавляет следующую функциональность:
#Поддерживает генерацию различных типов диаграмм:
#Диаграмма Ганта
#Майнд-карта
#Блок-схема
#Timeline проекта
#Инфографика
#Организационная структура
#Диаграмма процесса
#Создает временный файл с изображением диаграммы
#Возвращает диаграмму как изображение в чат

#Примеры вызова:

#Show Me Diagrams: Create a Gantt chart for a software development project with 5 milestones
#Show Me Diagrams: Generate a mind map for learning machine learning
#Show Me Diagrams: Design a flowchart for customer support process

import os
import asyncio
import contextlib
import tempfile
from typing import Dict, List
import uuid
import subprocess
import logging
from pathlib import Path

from ..env_utils import build_safe_subprocess_env
from .plugin import Plugin

logger = logging.getLogger(__name__)


def _strip_markdown_fences(code: str) -> str:
    text = (code or "").strip()
    if "```" not in text:
        return text
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text.replace("```plantuml", "").replace("```", "").strip()

class ShowMeDiagramsPlugin(Plugin):
    """
    Плагин для генерации различных диаграмм и визуализаций с использованием PlantUML
    """
    def __init__(self):
        self.diagram_types = {
            'gantt_chart': self._generate_gantt_chart,
            'mind_map': self._generate_mind_map,
            'flowchart': self._generate_flowchart, 
            'project_timeline': self._generate_project_timeline,
            'infographic': self._generate_infographic,
            'org_chart': self._generate_org_chart,
            'process_diagram': self._generate_process_diagram,
        }
        # Путь к JAR файлу PlantUML
        self.plantuml_jar = str(Path(__file__).parent / 'plantuml.jar')

        # Промпты для различных типов диаграмм
        self.diagram_prompts = {
            'gantt_chart': """Создай PlantUML код для диаграммы Ганта.
Используй следующие элементы:
- @startgantt/@endgantt
- Project starts
- Задачи в формате [Task] as [T1] lasts X days
- Связи между задачами
- Цветовое оформление
Описание: {description}
Заголовок: {title}""",

            'mind_map': """Создай PlantUML код для интеллект-карты (mind map).
Используй следующие элементы:
- @startmindmap/@endmindmap
- Центральный узел с *
- Ветви с разным количеством *
- Цветовое оформление
Описание: {description}
Заголовок: {title}""",

            'flowchart': """Создай PlantUML код для блок-схемы.
Используй следующие элементы:
- @startuml/@enduml
- start/stop
- if/then/else при необходимости
- Действия в формате :action;
- Стрелки --> для связей
Описание: {description}
Заголовок: {title}""",

            'project_timeline': """Создай PlantUML код для временной шкалы проекта.
Используй следующие элементы:
- @startuml/@enduml
- Временные метки @0, @5 и т.д.
- Описания событий
- Стилизация и цвета
Описание: {description}
Заголовок: {title}""",

            'infographic': """Создай PlantUML код для инфографики.
Используй следующие элементы:
- @startuml/@enduml
- rectangle для блоков
- Вложенные элементы
- Цветовое оформление
- Разные формы (rectangle, circle, artifact)
Описание: {description}
Заголовок: {title}""",

            'org_chart': """Создай PlantUML код для организационной диаграммы.
Используй следующие элементы:
- @startuml/@enduml
- Связи между элементами -->
- Стилизация узлов
- Группировка при необходимости
Описание: {description}
Заголовок: {title}""",

            'process_diagram': """Создай PlantUML код для диаграммы процесса.
Используй следующие элементы:
- @startuml/@enduml
- start/stop
- Действия в формате :action;
- Условия при необходимости
- Параллельные процессы при необходимости
Описание: {description}
Заголовок: {title}""",
        }

    def get_source_name(self) -> str:
        return "Show Me Diagrams"

    def get_spec(self) -> List[Dict]:
        return [{
            "name": "generate_diagram",
            "description": "Generate structured diagrams with labels (gantt, flowchart, mind map, project timeline, process diagram, org chart) from textual descriptions. Use for structured diagrams, not freeform art, photos, or decorative images.",
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string", 
                        "enum": list(self.diagram_types.keys()),
                        "description": "Type of diagram to generate"
                    },
                    "description": {
                        "type": "string", 
                        "description": "Detailed textual description of the diagram contents"
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional title for the diagram"
                    }
                },
                "required": ["type", "description"]
            }
        }]

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        diagram_type = (kwargs.get('type') or '').strip().lower()
        description = (kwargs.get('description') or '').strip()
        title = (kwargs.get('title') or 'Diagram').strip() or 'Diagram'
        user_id = kwargs.get('user_id')

        if not diagram_type or diagram_type not in self.diagram_types:
            return {
                "error": (
                    f"Unsupported diagram type: {diagram_type or '(empty)'}. "
                    f"Allowed types: {', '.join(self.diagram_types.keys())}"
                )
            }

        if not description:
            return {"error": "Description is required"}

        try:
            generator_method = self.diagram_types[diagram_type]
            puml_content, output_file = await generator_method(title, description, helper, user_id)
            if "```" not in puml_content:
                puml_content = "Текст для диаграммы в формате PlantUML:\n```plantuml\n" + puml_content + "\n```"
            return {
                "direct_result": {
                    "kind": "photo",
                    "format": "path",
                    "value": output_file,
                    "add_value": puml_content
                }
            }
        except Exception as e:
            logger.exception("Error generating diagram")
            return {"error": f"Error generating diagram: {str(e)}"}
    
    async def _generate_plantuml(self, puml_content: str, helper, user_id: int) -> tuple[str, str]:
        """Генерирует изображение из PlantUML кода"""
        puml_content = _strip_markdown_fences(puml_content)
        temp_dir = tempfile.gettempdir()
        file_name = f'diagram_{uuid.uuid4()}'
        puml_file = os.path.join(temp_dir, f'{file_name}.puml')
        output_file = os.path.join(temp_dir, f'{file_name}.png')
        success = False

        try:
            # Записываем PlantUML код во временный файл
            with open(puml_file, 'w', encoding='utf-8') as f:
                f.write(puml_content)

            # Запускаем PlantUML для генерации изображения
            result = await asyncio.to_thread(
                subprocess.run,
                ['java', '-DPLANTUML_SECURITY_PROFILE=SANDBOX', '-jar', self.plantuml_jar, '-tpng', puml_file, '-o', temp_dir],
                capture_output=True, text=True, timeout=60, check=False,
                env=build_safe_subprocess_env(),
            )

            # Пытаемся исправить ошибки до 3 раз
            attempts = 0
            max_attempts = 3

            while result.returncode != 0 and attempts < max_attempts:
                attempts += 1
                logger.error(
                    "Ошибка при генерации PlantUML изображения для %s (попытка %s/%s): %s",
                    file_name,
                    attempts,
                    max_attempts,
                    result.stderr,
                )

                # Читаем текущее содержимое файла
                with open(puml_file, 'r', encoding='utf-8') as f:
                    current_puml_code = f.read()

                repair_prompt = (
                    f"При генерации диаграммы возникла ошибка:\n{result.stderr}\n\n"
                    f"Вот текущий код PlantUML:\n\n{current_puml_code}\n\n"
                    "Исправь ошибку, так же проверь код на отсутствие других ошибок и "
                    "верни правильный код для PlantUML. Верни только исправленный код, "
                    "без комментариев и объяснений."
                )
                response, _ = await helper.ask(
                    repair_prompt,
                    user_id=user_id,
                    assistant_prompt=(
                        "Ты самый лучший специалист по генерации и исправлению ошибок "
                        "в коде для PlantUML."
                    ),
                )

                # Удаляем маркеры кода, если они есть
                generated_text = _strip_markdown_fences(response)
                puml_content = generated_text

                # Записываем исправленный код обратно в файл
                with open(puml_file, 'w', encoding='utf-8') as f:
                    f.write(generated_text)

                # Заново запускаем PlantUML для генерации изображения
                result = await asyncio.to_thread(
                    subprocess.run,
                    ['java', '-DPLANTUML_SECURITY_PROFILE=SANDBOX', '-jar', self.plantuml_jar, '-tpng', puml_file, '-o', temp_dir],
                    capture_output=True, text=True, timeout=60, check=False,
                    env=build_safe_subprocess_env(),
                )

                if result.returncode == 0:
                    logger.info("Ошибка исправлена с %s попытки для %s", attempts, file_name)
                    break

            if result.returncode != 0:
                stderr_text = (result.stderr or "").strip()
                logger.error(
                    "Не удалось исправить ошибки в PlantUML после %s попыток для %s: %s",
                    max_attempts,
                    file_name,
                    stderr_text,
                )
                detail = f": {stderr_text}" if stderr_text else ""
                raise Exception(
                    f"Не удалось сгенерировать диаграмму после {max_attempts} попыток{detail}"
                )

            # Проверяем, что файл был создан
            if not os.path.exists(output_file):
                raise Exception(f"Файл диаграммы не был создан: {output_file}")

            success = True
            return puml_content, output_file
        finally:
            with contextlib.suppress(OSError):
                if os.path.exists(puml_file):
                    os.remove(puml_file)
            if not success:
                with contextlib.suppress(OSError):
                    if os.path.exists(output_file):
                        os.remove(output_file)

    async def _generate_diagram_code(self, diagram_type: str, title: str, description: str, helper, user_id: int) -> str:
        """Генерирует PlantUML код с помощью ask"""
        prompt = self.diagram_prompts[diagram_type].format(
            description=description,
            title=title
        )
        plantuml_code, _ = await helper.ask(
            prompt=prompt,
            user_id=user_id,
            assistant_prompt="Ты помощник, который создает PlantUML код для диаграмм. Лучше тебя в этом не разбирается никто! Ты должен использовать все свои знания и навыки для того, чтобы помочь пользователю. Всегда используй цвета, стили, формы, размеры, шрифты, чтобы сделать диаграмму более наглядной, размещай код офомления в начале. Так же используй Creole синтаксис, OpenIconic, Emoji, чтобы сделать диаграмму более наглядной. Вернуть нужно только PlantUML код, никаких комментариев и объяснений, без лишних ковычек, это очень важно! Всегда проверяй сгенерированный код на ошибки и неточности, если есть ошибки, исправь их."
        )
        return plantuml_code.strip()

    async def _generate_gantt_chart(self, title: str, description: str, helper, user_id: int) -> tuple[str, str]:
        puml_code = await self._generate_diagram_code('gantt_chart', title, description, helper, user_id)
        return await self._generate_plantuml(puml_code, helper, user_id)

    async def _generate_flowchart(self, title: str, description: str, helper, user_id: int) -> tuple[str, str]:
        puml_code = await self._generate_diagram_code('flowchart', title, description, helper, user_id)
        return await self._generate_plantuml(puml_code, helper, user_id)

    async def _generate_mind_map(self, title: str, description: str, helper, user_id: int) -> tuple[str, str]:
        puml_code = await self._generate_diagram_code('mind_map', title, description, helper, user_id)
        return await self._generate_plantuml(puml_code, helper, user_id)

    async def _generate_project_timeline(self, title: str, description: str, helper, user_id: int) -> tuple[str, str]:
        puml_code = await self._generate_diagram_code('project_timeline', title, description, helper, user_id)
        return await self._generate_plantuml(puml_code, helper, user_id)

    async def _generate_infographic(self, title: str, description: str, helper, user_id: int) -> tuple[str, str]:
        puml_code = await self._generate_diagram_code('infographic', title, description, helper, user_id)
        return await self._generate_plantuml(puml_code, helper, user_id)

    async def _generate_org_chart(self, title: str, description: str, helper, user_id: int) -> tuple[str, str]:
        puml_code = await self._generate_diagram_code('org_chart', title, description, helper, user_id)
        return await self._generate_plantuml(puml_code, helper, user_id)

    async def _generate_process_diagram(self, title: str, description: str, helper, user_id: int) -> tuple[str, str]:
        puml_code = await self._generate_diagram_code('process_diagram', title, description, helper, user_id)
        return await self._generate_plantuml(puml_code, helper, user_id)
