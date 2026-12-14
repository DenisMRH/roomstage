# Источники и ограничения использования

RoomStage предназначен для учебных исследований. Проект не предусматривает коммерческое использование, оказание внешних услуг или распространение исходных наборов.

## Геометрия и изображения

Мы взяли планировки из [3D-FRONT](https://arxiv.org/abs/2011.09127), а модели мебели из [3D-FUTURE](https://arxiv.org/abs/2009.09633). Оба набора подготовили Huan Fu и соавторы. Правила поставщика приведены в [исходном соглашении](licenses/3D-FRONT.pdf). Их следует соблюдать при любом дальнейшем использовании. Материалы проекта содержат вычисленные проекции, параметры выборки, производные рендеры и результаты исследования. Разрешение на доступ к исходным архивам нужно получить у поставщика.

## Веса и программное обеспечение

[SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) основана на SDXL. Copyright (c) 2023 Stability AI. Мы обучили на синтетических интерьерах отдельный адаптер LoRA ранга 8 для слоёв перекрёстного внимания. Для модели и производных действуют условия [CreativeML Open RAIL++-M](licenses/SDXL.md), включая ограничения использования из приложения A. Базовые веса SDXL нужно загрузить отдельно. Планировщик мы обучили с нуля. Оба файла весов предназначены для исследований. Репозиторий не распространяет лицензии на чужие материалы от имени их авторов.

Сверяйтесь с условиями их авторов на карточках [ControlNet Depth](https://huggingface.co/diffusers/controlnet-depth-sdxl-1.0-small), [ControlNet Canny](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0-small), [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), [Mask2Former](https://huggingface.co/facebook/mask2former-swin-base-ade-semantic), [ZoeDepth](https://huggingface.co/Intel/zoedepth-nyu), [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) и [CLIP](https://huggingface.co/openai/clip-vit-large-patch14). Список ревизий и SHA-256 файлов приведён в каталоге config.
