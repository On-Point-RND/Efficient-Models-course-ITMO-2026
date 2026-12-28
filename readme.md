# [Efficient-Models-course-ITMO-2026](https://github.com/On-Point-RND/Efficient-Models-course-ITMO-2025)


### Воспроизведение статей - результаты заданий курса.
На [страничке воспроизведения результатов](hw2_reproductions.md) находятся ссылки на репозитории с презентациями и отчетами о воспроизведении статей. Работы сгруппированы по статьям.


## Предыдущие итерации курса

- [ИТМО 2025](https://github.com/On-Point-RND/Efficient-Models-course-ITMO-2025)
- [ШАД 2026](https://github.com/On-Point-RND/CEFM-2026-Computationally-Efficient-Models-YDS)

## Задания и оценивание

| Задание | Описание | Выдаем | Сдаем | Баллы |
|---------|----------|--------|-------|-------|
| ДЗ-1 | Профилировка и расчет сверток | 19.09.2026 | 26.09.2026 | 5 |
| ДЗ-2 | Воспроизводим и объясняем статьи | 28.09.2026 | 10.10.2026 | 5 |
| Проект | Групповой проект | 28.09.2026 | 05.12.2026 | 10 |
| ДЗ-3 | Задания на Triton | 10.10.2026 | 05.12.2026 | 10 |
| **Итого** | | | | **30** |

### Система оценок

Максимальный балл: **30**.

| Баллы | Оценка |
|-------|--------|
| 18–20 | Зачет  |
| 21–25 | Хорошо  |
| 26–30 | Отлично |

## Расписание курса

Каждое занятие длится полтора часа (1,5 ч).

- **Лекции** — по субботам, 09:50–11:20
- **Практики** — по понедельникам, 20:30–22:00

| № | Формат | Дата | День / время | Название и описание |
|---|--------|------|--------------|---------------------|
| 1 | Лекция | 19.09.2026 | сб 09:50–11:20 | **Лекция: Мотивация к курсу и что такое вычислительная эффективность.** От чего зависит эффективность работы моделей |
| 2 | Практика | 21.09.2026 | пн 20:30–22:00 | **Практика: Профилировка моделей с PyTorch Profiler** |
| 3 | Лекция | 26.09.2026 | сб 09:50–11:20 | **Лекция: Аппаратное обеспечение и низкоуровневые решения.** Введение в вычислительные устройства, как работают CPU и GPU память |
| 4 | Практика | 28.09.2026 | пн 20:30–22:00 | **Практика: Введение в Triton.** Примеры программирования кернелей на Triton |
| 5 | Лекция | 03.10.2026 | сб 09:50–11:20 | **Лекция: Квантизация.** Основные методы и подходы к квантизации |
| 6 | Практика | 05.10.2026 | пн 20:30–22:00 | **Практика: Реализация квантования с LSQ.** Квантование с PyTorch на CPU |
| 7 | Практика | 10.10.2026 | сб 09:50–11:20| **Triton + Quant** |
| 8 | Лекция | 12.10.2026 | пн 20:30–22:00 | **Лекция: Прунинг и спарсификация.** Обзор основных методов спарсификации моделей, мотивация почему это работает и какие типы спарсификации бывают |
| 9 | Лекция | 17.10.2026 | сб 09:50–11:20 | **Лекция / Практика: JIT and Compile в PyTorch 2.0.** Погружение в JIT trace, JIT compile и Compile. Практика: работа с JIT, конвертация модели в ONNX. Ускорение модели с JIT и Compile |
| 10 | Практика | 19.10.2026 | пн 20:30–22:00 | **Практика: Структурный и неструктурный прунинг для VGG** |
| 11 | Лекция | 24.10.2026 | сб 09:50–11:20 | **Лекция: Продвинутый прунинг** — обучение и другое |
| 12 | Практика | 26.10.2026 | пн 20:30–22:00 | **Практика: Экстремальный прунинг** |
| 13 | Лекция | 31.10.2026 | сб 09:50–11:20 | **Лекция: Автоматический поиск архитектур** |
| 14 | Практика | 02.11.2026 | пн 20:30–22:00 | **Практика: Подбор гиперпараметров для моделей + TPE** |
| 15 | Лекция | 07.11.2026 | сб 09:50–11:20 | **Лекция: Оптимизация обучения LLM** |
| 16 | Лекция | 09.11.2026 | пн 20:30–22:00 | **Лекция: Дата-эффективность** |
| 17 | Лекция | 14.11.2026 | сб 09:50–11:20 | **Лекция: Оптимизации инференса LLM** |
| 18 | Практика | 16.11.2026 | пн 20:30–22:00 | **Лекция: Эффективные трансформеры** |
| — | Защита | 05.12.2026 | сб 09:50–11:20 | **Защита проектов** |
| — | Защита | 07.12.2026 | пн 20:30–22:00 | **Защита проектов** |
| — | Защита | 12.12.2026 | сб 09:50–11:20 | **Защита проектов** |


# Финальные проекты  по категориям — ссылка на презентации, репозиторий и отчет


## Квантизация и ускорение LLM

- Llama-3.2-1B-Instruct на A100 — сравнение BF16 и INT4 на WikiText-2  
  [GitHub](<https://github.com/gerfx/efficient_nn_project_triton-w4a16>) · [Презентация](<https://docs.google.com/presentation/d/1a-EGRCUH7OoMjhVwIyIZK3Kp27BuYPxKyEXus_rSpAs/edit?slide=id.h71011b4944fa7d39_11_82>) · [Отчёт](<https://docs.google.com/document/d/1STyBtwCHf-s33xnQsxdBWF6FUQSP3sjQBTjGdlRctB8/edit?usp=sharing>)
- INT4-квантизация весов Llama-3.2-1B-Instruct и умножение на BF16-активации в Triton  
  [GitHub](<https://github.com/SfBalaba/efficient_models_project/tree/main>) · [Презентация](<https://github.com/SfBalaba/efficient_models_project/blob/main/reports/int4_quantization_on_triton.pptx.pdf>) · [Отчёт](<https://github.com/SfBalaba/efficient_models_project/blob/main/reports/final.md>)
- Llama-3.2-1B-Instruct — распаковка INT4-весов во время матричного умножения  
  [GitHub](<https://github.com/NeoRassinin/kernel-triton>) · [Презентация](<https://github.com/NeoRassinin/kernel-triton/blob/main/docs/defense/slides.pdf>) · [Отчёт](<https://github.com/NeoRassinin/kernel-triton/blob/main/docs/defense/report.pdf>)
- Групповая INT4-квантизация линейных слоёв Llama с активациями BF16  
  [GitHub](<https://github.com/Mayonnaise-Slap/cautious-chainsaw>) · [Презентация](<https://docs.google.com/presentation/d/1Y-yTO8F92CQ-4CvSXiBnAo5IFM_d1UNc/edit?usp=drive_link&ouid=100957691977927232797&rtpof=true&sd=true>) · [Отчёт](<https://github.com/Mayonnaise-Slap/cautious-chainsaw/blob/main/REPORT.md>)
- Llama-3.2-1B-Instruct на NVIDIA L4 — расход памяти после квантизации 113 линейных слоёв  
  [GitHub](<https://github.com/MaksKhan/Efficient-Models-ITMO-2026-project>) · [Презентация](<https://github.com/MaksKhan/Efficient-Models-ITMO-2026-project/blob/main/ITMO_Efficient_NN_project.pdf>) · [Отчёт](<https://github.com/MaksKhan/Efficient-Models-ITMO-2026-project/blob/main/reports/PROJECT_REPORT.md>)
- Triton-ядра для Llama — упаковка INT4-весов в INT8 и INT32 и инференс модели  
  [GitHub](<https://github.com/EfficientNN/Efficient-Models-course-ITMO-2026>) · [Презентация](<https://docs.google.com/presentation/d/1_2nXWTGnQ0cZiVqHUdxbO4203BnbsYNdHlmt2_EWc7Q/edit?slide=id.p>) · [Отчёт](<https://docs.google.com/document/d/1hgcdbZJWPvUF8gCtjUHmVDy3GM1a309iEGLliB0PCj8/edit?tab=t.0>)
- W4A16 на Triton — групповая квантизация и инференс Llama-3.2-1B  
  [GitHub](<https://github.com/AccessAndrei/triton-kernels-w4a16>) · [Презентация](<https://docs.google.com/presentation/d/1VaLQo_OoSb5DaBHfyC87fktG_651hfd2k4mQ9XWJHuY/edit?usp=sharing>)
- INT4-инференс Llama-3.2-1B на Triton  
  [GitHub](<https://github.com/rezitdinovAR/efficient-nn-project/tree/main/int4_inference>) · [Презентация](<https://github.com/rezitdinovAR/efficient-nn-project/blob/main/presentation/slides.pdf>) · [Отчёт](<https://github.com/rezitdinovAR/efficient-nn-project/blob/main/docs/REPORT.md>)
- Triton-ядра для квантизации весов и инференса Llama-3.2-1B  
  [GitHub](<https://github.com/AITH-Triton-Quantization-Project/triton_quantization>) · [Презентация](<https://github.com/AITH-Triton-Quantization-Project/triton_quantization/blob/main/report/INT4_Llama_short.pdf>) · [Отчёт](<https://github.com/AITH-Triton-Quantization-Project/triton_quantization/blob/main/project_report.md>)
- Квантизация Llama-3.2-1B-Instruct на Triton и сравнение с BF16  
  [GitHub](<https://github.com/vladislavkruglikov/effdl-itmo/tree/master/project>) · [Презентация](<https://docs.google.com/presentation/d/1gv7urfONAyyk4A_DB9ZdLZOlCa5k3DSAydVPul-Q56c/edit?usp=sharing>)
- Llama на NVIDIA Tesla T4 — сравнение FP16 × INT4 и FP16 × FP16  
  [GitHub](<https://github.com/VyrodovMikhail/aith-efficient-models/tree/main/project>) · [Презентация](<https://github.com/VyrodovMikhail/aith-efficient-models/blob/main/project/docs/presentation.pdf>) · [Отчёт](<https://github.com/VyrodovMikhail/aith-efficient-models/blob/main/project/docs/report.pdf>)
- Ускорение GUI-Owl 1.5 2B на Triton  
  [GitHub](<https://github.com/bzavolovich/ITMO_MS3_EfficientModels/tree/project/project>) · [Презентация](<https://github.com/bzavolovich/ITMO_MS3_EfficientModels/blob/main/project/presentation/slides.pdf>) · [Отчёт](<https://github.com/bzavolovich/ITMO_MS3_EfficientModels/blob/main/project/REPORT.md>)
- INT4-квантизация Llama 3.2 — влияние размера группы на память и перплексию  
  [GitHub](<https://github.com/Xenox-developer/Efficient-NN/tree/main/Project>)
- INT4-веса Llama на Triton — расход памяти, задержка матричного умножения и перплексия  
  [GitHub](<https://github.com/ZPM07/LLM-triton-quantization>) · [Презентация](<https://drive.google.com/file/d/1wnVJD7mN08LKmoAEyOYkq_bO78jk8r_q/view?usp=sharing>) · [Отчёт](<https://github.com/ZPM07/LLM-triton-quantization/blob/main/README.md>)
- Квантизация Qwen2.5-1.5B — сравнение FP16, bitsandbytes и методов семейства GPTQ  
  [GitHub](<https://github.com/karinaDen/efficient-nn-quantization>) · [Презентация](<https://github.com/karinaDen/efficient-nn-quantization/blob/main/docs/presentation.pdf>) · [Отчёт](<https://github.com/karinaDen/efficient-nn-quantization/blob/main/REPORT.md>)

## Механизмы внимания

- Вычислительная эффективность механизмов внимания  
  [GitHub](<https://github.com/marijanbjc/attention-mechanisms>) · [Презентация](<https://disk.yandex.ru/i/Svvt_G_VdDrQ1Q>) · [Отчёт](<https://disk.yandex.ru/i/e9UGMvx38zILEg>)
- Сравнение полного, линейного и рекуррентного внимания  
  Ссылки на материалы не указаны.
- Compare Attention — эксперименты с механизмами внимания в PyTorch  
  [GitHub](<https://github.com/catfr0g/compare-attentions/tree/master>) · [Презентация](<https://github.com/catfr0g/compare-attentions/blob/master/final_reports/eff-nn-%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82.pdf>) · [Отчёт](<https://github.com/catfr0g/compare-attentions/blob/master/final_reports/report.md>)
- Сравнение механизмов смешивания токенов по скорости, памяти и качеству  
  [GitHub](<https://github.com/DevDenus/EffDL_AttentionBenchmark>) · [Презентация](<https://docs.google.com/presentation/d/1pdEIQn_4hXcNd-p3nZAkfImuCqpcpCQg/edit?usp=sharing&ouid=111877879238058475587&rtpof=true&sd=true>) · [Отчёт](<https://drive.google.com/file/d/1E7xhlHgHmGC86dkjGcVP-6kCWsZKLeP7/view?usp=sharing>)
- Когда линейное внимание обгоняет полное?  
  [GitHub](<https://github.com/FD-AX/attention-benchmarks>) · [Презентация](<https://github.com/FD-AX/attention-defense/blob/main/presentation.pdf>) · [Отчёт](<https://github.com/FD-AX/attention-defense/blob/main/report.pdf>)
- Механизмы внимания и рекуррентные модели — эксперименты на последовательностях  
  [GitHub](<https://github.com/Lofftavelglarn/attn-compare>)
- Сравнение десяти механизмов внимания на NVIDIA A100 по скорости и расходу памяти  
  [GitHub](<https://github.com/Al-Nator/Attention-benchmarking>) · [Презентация](<https://github.com/Al-Nator/Attention-benchmarking/blob/main/presentation/attention.pdf>)

## Эффективный ранг активаций

- Выбор ширины слоёв по эффективному рангу в сравнении с равномерным сужением и прунингом  
  [GitHub](<https://github.com/lm-cyber/efficient_rank>) · [Презентация](<https://github.com/lm-cyber/efficient_rank/blob/main/docs/presentation.pdf>) · [Отчёт](<https://github.com/lm-cyber/efficient_rank/blob/main/docs/report.pdf>)
- Поиск компактных архитектур по эффективному рангу и сравнение с критериями прунинга  
  [GitHub](<https://github.com/RT41yo/project_rank/tree/main>) · [Презентация](<https://docs.google.com/presentation/d/1WufA7Yl-n3RBNEJj5f5k6GHsSAeUPBrPcVsnfxSU5RU/edit?usp=sharing>)
- Выбор ширины слоёв по эффективному рангу в ResNet-18, ViT и GPT  
  [GitHub](<https://github.com/boboxa2010/eff-rank>) · [Презентация](<https://github.com/boboxa2010/eff-rank/blob/main/docs/main.pdf>) · [Отчёт](<https://github.com/boboxa2010/eff-rank/blob/main/docs/report.pdf>)
- Эффективный ранг активаций для выбора ширины слоёв ResNet-18 и ViT  
  [GitHub](<https://github.com/loginpleaseru/erank>) · [Презентация](<https://github.com/loginpleaseru/erank/blob/main/Eff%20rank.pdf>) · [Отчёт](<https://github.com/loginpleaseru/erank/blob/main/report.pdf>)
- Сжатие ResNet-20 и ViT-Tiny по эффективному рангу активаций  
  [GitHub](<https://github.com/akhamitsaev/Effective_Rank_NN>) · [Презентация](<https://github.com/akhamitsaev/Effective_Rank_NN/blob/main/docs/presentation.pdf>) · [Отчёт](<https://github.com/akhamitsaev/Effective_Rank_NN/blob/main/docs/report.pdf>)
- Effective Rank — эффективный ранг  
  [GitHub](<https://github.com/PythonPPPP/Effective-Rank>)

## Обучение и дистилляция на SST-2

- Дистилляция модели с 400 млн параметров в энкодер с 17 млн на 10% разметки SST-2  
  [GitHub](<https://github.com/PE51K/itmo-ai-talent-hub-efficient-models-course>) · [Презентация](<https://github.com/PE51K/itmo-ai-talent-hub-efficient-models-course/blob/main/project/slides/ITMO_Knowledge_Distillation_SST2_2026.pptx>) · [Отчёт](<https://github.com/PE51K/itmo-ai-talent-hub-efficient-models-course/blob/main/report.pdf>)
- Отбор 10% примеров SST-2 для обучения ModernBERT  
  [GitHub](<https://github.com/Angmtlln/Data-Efficient-Training-Knowledge-Distillation/tree/integration/final>) · [Презентация](<https://github.com/Angmtlln/Data-Efficient-Training-Knowledge-Distillation/blob/integration/final/docs/submission/presentation.pdf>) · [Отчёт](<https://github.com/Angmtlln/Data-Efficient-Training-Knowledge-Distillation/blob/integration/final/docs/submission/report.pdf>)
- Дистилляция ModernBERT — влияние выбора 10% данных SST-2 на accuracy и F1  
  [GitHub](<https://github.com/aith-effnn-data-efficient-distilation/data-efficient-distillation>) · [Презентация](<https://github.com/aith-effnn-data-efficient-distilation/data-efficient-distillation/blob/main/docs/defense.pdf>) · [Отчёт](<https://github.com/aith-effnn-data-efficient-distilation/data-efficient-distillation/blob/main/docs/research-report.md>)
- Обучение ModernBERT на 10% SST-2  
  [GitHub](<https://github.com/IldarAkhmet/EfficientNN/tree/master/project/code>) · [Презентация](<https://github.com/IldarAkhmet/EfficientNN/blob/master/project/presentation.pdf>) · [Отчёт](<https://github.com/IldarAkhmet/EfficientNN/blob/master/project/report.md>)

## Распознавание речи

- Whisper на CPU — скорость и качество распознавания английской речи в реальном времени  
  [GitHub](<https://github.com/K-Grachev-2106756/whisper-realtime/tree/quantization>) · [Презентация](<https://docs.google.com/presentation/d/1MFeHtB4nJLOpTLPROcYCYgTDLgDJJIaEOsq0VzKFyBk/edit?usp=sharing>) · [Отчёт](<https://docs.google.com/document/d/148F0ONfb8fqSfdOpP-j3KzFmR1TOVfk62xdrmzm3bKg/edit?usp=sharing>)
- Ускорение Whisper Small в whisper.cpp для русской и английской речи  
  [GitHub](<https://github.com/mnenadoeloo/EDLM_Whisper_Boost/tree/main>) · [Презентация](<https://github.com/mnenadoeloo/EDLM_Whisper_Boost/blob/main/presentation/whisper-small-team.pdf>) · [Отчёт](<https://github.com/mnenadoeloo/EDLM_Whisper_Boost/blob/main/presentation/whisper-small-team-report.pdf>)

## Модели на устройствах Apple

- VoiceLab — синтез речи с Kokoro на Mac и iPhone с помощью MLX и ExecuTorch  
  [GitHub](<https://github.com/ssenichev/Efficient-Models-course-ITMO-2026/tree/codex/tts-project-plan>) · [Отчёт](<https://github.com/ssenichev/Efficient-Models-course-ITMO-2026/blob/codex/tts-project-plan/project/tts/README.md>)
- AnimeGANv2 Paprika на iPhone — статическая INT8-квантизация и сравнение CPU и GPU  
  [GitHub](<https://github.com/s1kiri/efficient-models-itmo-2026/tree/main/project>) · [Презентация](<https://github.com/s1kiri/efficient-models-itmo-2026/blob/main/project/docs/presentation.pdf>) · [Отчёт](<https://github.com/s1kiri/efficient-models-itmo-2026/blob/main/project/docs/report.pdf>)

## Бинарные нейронные сети

- Бинарные свёрточные сети W1A1 и инференс на Triton для CIFAR-100 и Google Speech Commands  
  [GitHub](<https://github.com/DKazhekin/ITMO_Quant_Project>) · [Презентация](<https://docs.google.com/presentation/d/1zFvWzt1Kl0dhcj09RrEGT5CinBTVGq9xpA7WXMZ2Fp8/edit?usp=sharing>) · [Отчёт](<https://github.com/DKazhekin/ITMO_Quant_Project/blob/main/docs/report.md>)

## Прунинг

- Неструктурный прунинг MobileNetV5-300M на ImageNet  
  [GitHub](<https://github.com/ZeusThunderer/mobilenetv5-pruning>) · [Презентация](<https://github.com/ZeusThunderer/mobilenetv5-pruning/blob/main/submission/slides.pdf>) · [Отчёт](<https://github.com/ZeusThunderer/mobilenetv5-pruning/blob/main/submission/report.pdf>)

## Архитектуры Vision Transformer

- Повторное применение блоков Vision Transformer для классификации изображений CIFAR-10  
  [GitHub](<https://github.com/doublefc/Efficient_NN/tree/main/project>) · [Презентация](<https://github.com/doublefc/Efficient_NN/tree/main/project_presentation>) · [Отчёт](<https://github.com/doublefc/Efficient_NN/tree/main/project_report>)

## Обзоры научной литературы

- Revision — полуавтоматическая подготовка концептуальных обзоров литературы  
  [GitHub](<https://github.com/Mixlazer/Framework-for-the-semi-automated-creation-of-a-conceptual-literature-review>) · [Презентация](<https://github.com/Mixlazer/Framework-for-the-semi-automated-creation-of-a-conceptual-literature-review/blob/main/presentation.pptx>) · [Отчёт](<https://github.com/Mixlazer/Framework-for-the-semi-automated-creation-of-a-conceptual-literature-review/blob/main/report.pdf>)
- Research Atlas — обзоры «Человек и ИИ» и «Общая память агентов»  
  [GitHub](<https://github.com/nZiben/research-atlas>) · [Презентация](<https://docs.google.com/presentation/d/1wjEQUdjgcU9j0v6dhEb8oPAmGQx8j9Rf/edit?usp=sharing&ouid=106323221246306151469&rtpof=true&sd=true>) · [Отчёт](<https://github.com/nZiben/research-atlas/blob/main/docs/course-report.md>)


