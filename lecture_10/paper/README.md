# Статья недели к лекции 10

**Packer C., Wooders S., Lin K., Fang V., Patil S. G., Stoica I., Gonzalez J. E. MemGPT: Towards LLMs as Operating Systems.** arXiv:2310.08560, 2023. https://arxiv.org/abs/2310.08560

Файл: `Packer_et_al_2023_MemGPT_arXiv_2310.08560.pdf`.

Читать разделы 1, 2 и 3.1. В них описано:

- почему окно контекста модели устроено как оперативная память, а внешнее хранилище как диск;
- из чего состоит основной контекст: системная инструкция, рабочий контекст, очередь сообщений;
- как менеджер очереди вытесняет старые сообщения в память вызовов и пишет сводку;
- какими функциями модель сама читает и пишет рабочий контекст и архив;
- как память проверяется на задаче извлечения из глубокой памяти диалога (DMR).

Вопрос к статье: какие части памяти MemGPT есть у агента практикума 10 и почему в опыте Е2 модель ни разу не вызвала поиск по архиву, хотя в MemGPT это основной способ вспомнить.

Дополнительно:

- **Chhikara P. и др.** Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory. arXiv:2504.19413, 2025.
- **Park J. S. и др.** Generative Agents: Interactive Simulacra of Human Behavior. UIST, 2023. arXiv:2304.03442.
- **Liu N. F. и др.** Lost in the Middle: How Language Models Use Long Contexts. TACL, 2024. arXiv:2307.03172.

Полный список литературы стоит на последних кадрах слайдов.
