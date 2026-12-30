# Интернет-исследование блокеров 50 tok/s @ 384–512K (30.12.2026)

Цель: собрать по каждому блокеру теорию, готовые реализации и оценить
применимость к нашему движку (Qwen4-35B-A3B IQ3_S, Ryzen 7 5700G AVX2-only,
RTX 2060 6 GB, Vulkan, 512K host-KV, turbo-universal drafter).

Текущая точка отсчёта: 37.5K warm **29.4 tok/s**, forward 30.3 мс/ток,
GPU busy 18.2 мс/ток, CPU experts 8.9 мс, прочее 7.0 мс, acceptance
2.17 ток/verify (8K: 31.7 tok/s, acceptance 2.55). `idx+topk` 0.68 мс/ток
на 37.5K, `kvc_copy` 0.31 мс/ток, выходная голова 2.23 мс/ток.

---

## 1. Indexer / top-k (QSA) на длинном контексте

**Теория.** У Qwen4 (qwen4exp) разреженное внимание QSA: lightning indexer
скореет все блоки кэша (пулы по 4 токена) и оставляет top-k. Стоимость
indexer-скана O(L) на слой за токен; на длинном контексте это становится
главной статьёй декода (в MLI: «at long context this indexer scan, not the
sparse attention it feeds, is where the decode time goes»). У нас
`idx_nblk = LMX_IDX_CTX/4 = 131073` против ~9.4K на 37.5K — линейно ~14×.

**Готовые реализации:**

- llama.cpp qwen4exp:
  - gather-based sparse attention для decode: выбранные top-k ячейки
    собираются в компактный буфер, внимание идёт по ним, а не по маске на
    весь кэш. 130K decode **+50%** (15.7→23.6 t/s), 62K +19%, 31K +6%:
    https://github.com/ggml-org/llama.cpp/commit/50d50ba ,
    https://github.com/ggml-org/llama.cpp/pull/33007
  - `ggml_internal_top_k_rows` и flash attention по row lists на Vulkan
    (release b13305): на 32K depth список 18432 строки из 33280, FA по
    спискам 1.2/1.9 мс/слой против 1.7 мс dense.
  - fused QSA top-k radix select (gather + add + top_k в одном шейдере):
    https://github.com/ggml-org/llama.cpp/pull/28032
  - выбор top-k через argsort на >1024 элементах (комментарий: QSA-слой
    доминирует рост стоимости от глубины):
    https://github.com/ggml-org/llama.cpp/commit/ae1f42f
  - topk_nary_search / radix (PR #34442): K=512, 32K context 22.9→6.8
    (2.7–3.4× на самом top-k): https://github.com/ggml-org/llama.cpp/pull/34442
  - индексный кэш только K (без нечитаемого V) и q8_0 при f8 KV; chunked
    QSA prefill (LLAMA_QSA_CHUNK, по умолчанию 1024) и sparse prefill:
    https://github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/docs/LONG_CONTEXT_QWEN4.md
- Intel/Qwen4 Vulkan-форк (synacktic/llama.cpp, ветка qwen4-b390-vulkan):
  - fused GET_ROWS + LIGHTNING_INDEXER, пулинг внутри шейдера индексатора
    (5× меньше трафика, −1.5 мс/ток на 64K и −4.8 мс/ток на 185K);
  - SIMD16 indexer: −~10× латентности (157 µs на 16K, 416 µs на 64K на
    10 QSA-слоях); XMX coopmat prefill-шейдер;
  - TOP_K_MASK_FA (mask-free sparse FA), graph-optimizer сохраняет QSA
    паттерны.
  https://github.com/synacktic/llama.cpp/tree/qwen4-b390-vulkan/docs/backend/Vulkan-Qwen4-B390.md
- RDNA3/HIP движок под ту же модель (Theblackcat98/rdna3-qwen4-opt):
  - bespoke HIP-движок: int8 sdot4 256K Lightning Indexer **58 µs**,
    GQA-8:1 sparse FA 70 µs; MTP-2 на 256K ~144 tok/s (20 GB VRAM);
  - Vulkan-патчи: batched single-dispatch MUL_MAT_ID, multi-token MTP
    verify fusions, zero-per-node-alloc `ggml_vk_graph_optimize`, слияния
    HC_POST_GATE_SHORT/RMS_NORM_SCALE/MUL_MAT_SCALE.
  https://github.com/Theblackcat98/rdna3-qwen4-opt
- Multi-layer Indexer (MLI) + IndexCache (не lossless):
  - IndexCache (arXiv 2603.12201): соседние слои DSA выбирают почти одни
    и те же токены; indexer запускается на 1/2–1/4 слоёв, остальные берут
    прошлый выбор. На 200K decode 58→86 tok/s (1.48×), но это меняет
    выбор токенов (LongBench/RULER в норме, но не бит-в-бит).
  - MLI (arXiv 2611.03768, NeurIPS LCFM 2026): слой l слушает выбор
    indexer-а слоя l−1, пока его собственный indexer считается
    параллельно с attention; +20–26% decode на DeepSeek-V3.2, код
    https://github.com/ArjunKrishnak/dsa-multi-layer-indexer

**Применимость к нам.**
- Наш indexer уже fused q8 (KBLK_Q8), sparse gather в VRAM scratch,
  NSEL=512 и 3-pass radix split top-k для m_n≤8. По top-k мы уже близки
  к лучшему из llama.cpp; радикального выигрыша только в top-k нет.
- Главное отличие: `idx_scorek.glsl` (KBLK_Q8) в горячем цикле делает
  `int8 → float` поштучно (`Q8_K4`: сдвиги + `float(int(...))`) и умножает
  на f32 q. Это счётчик конверсий, а не int8-dot. У конкурентов indexer
  считается int8/DP4A/sdot4 (58 µs на 256K у HIP-движка; на 2060 это не
  58 µs, но векторные int8-операции убирают конверсии). Кандидат:
  `GL_EXT_integer_dot_product` / `dotPacked4x8` (или int8-накопление с
  q8-квантованным q-вектором) + prefetch. Это небольшая квантизация
  запроса indexer (как уже принятый KBLK_Q8), нужен parity/quality тест.
- Проверить долю `idx_score` vs `itopk` на 220/384/500K до выбора.
- MLI/IndexCache — сильный рычаг на 500K, но это приближение выбора
  токенов → только после замера качества и явного согласия; не дефолт.

---

## 2. KV-кэш и kvcopy на 500K

**Что у нас.** KV страницы в host RAM (BDA), persistent 4-way set-assoc
блочный кэш в VRAM (`LMX_KV_CACHE`, `LMX_KVC_BLOCKS=32768`), на промахе
блоки копируются host→VRAM (`kvc_copy`). 8192→32768 дало 2.34→0.13 мс/ток
на 8K (18×) и 0.31 мс/ток на 37.5K ценой ~79 expert slots. На 500K
32768 блоков (4 токена = 128K токенов слота) могут стать узкими; рост
`kvc_copy`/промахов надо мерить, P64/P128 стоят ещё слотов.

**Реализации:**
- llama.cpp `--kv-offload-dir` (PR #34174, merged 21.12.2026): KV
  sparse-attention слоёв QSA/DSA уходит в разреженный mapped-файл; attention
  читает выбранные indexer-ом ячейки как `kv_rows`. Для случая, когда KV
  не влезает в VRAM; на Linuх файл sparse, ~80% KV вне VRAM.
  https://github.com/ggml-org/llama.cpp/pull/34174
- llama.cpp qwen4exp QSA: indexer-кэш q8_0 (при f8 KV) и K-only: на 98K
  ～960 MiB → 255 MiB, на 256K ~2.6 GiB → 0.7 GiB (двухкарточный конфиг);
  у нас уже KBLK_Q8 и K-only.
- Sparse FA по квантованному KV: Vulkan PR 29639; CUDA issue #33776 —
  на q4_0/q8_0 KV плотный путь FA часто быстрее до контекста ~16× top-k.
  У нас свой gather/short-list путь — проверять на 500K, что `attn` не
  растёт с L.
- Квантование KV: TurboQuant/TCQ (Vulkan-форк destroyor/llama-vulkan-dflash,
  3.25 bpv, ~5× сжатие, заявлено «within 2%» на длинном контексте),
  LMCache TurboQuant serde 4-bit (context score 0.834→0.807 на 64 примерах
  CLBench). Это lossy и для cross-request reuse/L2, не для нашего
  single-request per-token пути; не брать без согласия.
- LMCache (https://github.com/LMCache/LMCache) — про переиспользование
  префиксов между запросами и tiered storage, не про ускорение одного
  токена; для OpenCode-сессий с повторяющимся префиксом полезен только
  как идея host cache (у нас host KV уже есть).

**Вывод.** Сначала профиль 220/384/500K: hit-rate KVC и `kvc_copy`.
Если kvcopy растёт — P64/P128 или вытеснение KV-слотов; lossy KV-квант
не трогать. Indexer-кэш у нас уже в хорошем состоянии.

---

## 3. MoE-кэш экспертов и CPU-эксперты

**Что у нас.** 6 GB VRAM не держит 10240 экспертов (14.5 GB): ~1447
слотов, hit ~83%, 17% промахов считаются на CPU (8.9 мс/ток на 37.5K).
Вытеснение: density = counts / MiB (по частоте), прогрев по counts.
CPU: Ryzen 7 5700G, **только AVX2/FMA/F16C (avx_vnni и AVX-512 нет)**.
`experts_weighted` — 1 токен, `experts_batch` — окно verify до 8 токенов
через `dot_k_multi` (уже переиспользует декодирование веса).

**Eviction/prefetch исследования (MoE-Infinity):**
- Симулятор и реальные трассы Qwen3-30B-A3B / 235B: лучший онлайн-эвиктор
  **LCNU** (layer-cycle next-use: EMA вероятности роутинга, α=0.3, β=0.5,
  prior=top_k/E; для prefill+decode — `lcnu_p`, prefill не считает
  доказательством роутинга). Против LFU с same-id prefetch даёт −31–62%
  stall (зависит от размера кэша), +9–24% от prefill-aware варианта.
- Предсказание следующего слоя: kNN по траекториям роутинга (банк 8192
  токенов/слой, ~1 MB/слой; можно урезать до 2048 токенов) даёт
  recall@8 0.78/0.71 против 0.61/0.56 у co-activation и 0.44 у
  previous-token. Дефолт рекомендаций: LCNU + kNN co-activation prefetch
  (1 слой вперёд, 8 кандидатов, ≤2 передачи).
  https://github.com/EfficientMoE/MoE-Infinity/blob/main/benchmarks/cache_simulator/research/recommendations.md
  https://github.com/EfficientMoE/MoE-Infinity/blob/main/benchmarks/cache_simulator/research/prefetch_eviction_study.md
- ProMoE (https://arxiv.org/html/2410.22134v3): gate-lookahead предиктор
  (MLP на скрытом состоянии) + stride prefetch, ~90% per-layer accuracy;
  требует обучения/доступа к скрытому состоянию. SiDA-MoE (arXiv 2310.18859)
  — offline LSTM. Для нас: ценность предиктора ниже, потому что промах не
  PCIe-чтение, а CPU-вычисление; но LCNU-эвикция (без изменения роутинга)
  напрямую поднимает hit rate и режет CPU-время — почти бесплатный рычаг.
  Оговорка: наш `route_biased` использует residency (lam/prot), поэтому
  смена набора резидентных экспертов может менять роутинг; при lam=0/без
  bias — строго lossless.
- In-graph MoE cache в llama.cpp: PR #34267 (`--moe-cache-cpu-share`:
  device сам решает промахи, CPU считает их из графа без split/host sync;
  https://github.com/ggml-org/llama.cpp/pull/34267), #33963 (lookup/fill
  в графе), #34984 (Vulkan MoE cache; Windows host sync ~18.5 мс/ток →
  −7%). Идея для нашего «other»/fence: убрать host-синхронизацию на
  каждом MoE-слое (см. §4).
- Drenlin fork (RDNA2 Vulkan): in-graph MoE cache, Vulkan MoE upload staging
  ring + ReBAR direct copy (стоковый Vulkan упирался в 5.6 GB/s на
  unpinned H2D); CPU ReBAR writes оказались быстрее GPU PCIe GTT reads.
  https://github.com/Drenlin/llama.cpp_rdna2-vulkan-tune

**CPU-ядра IQ3_S / i-quant:**
- Stratat PR #43 «AVX2 multi-token i-quant row kernels»: на AVX2-only CPU
  веса декодируются один раз на окно до 8 токенов; IQ3_S 3 токена в
  ~2.1× быстрее ggml; на Ryzen 5700X3D в реальном движке с `--spec 4`
  43–46 → ~59 tok/s. На 1 токен IQ3_S у них всё ещё медленнее ggml —
  выигрыш только в verify-окне. https://stratat.com/en/pulls/43
  (и PR #2215 single-token exact +6% на IQ3_S https://stratat.com/en/pulls/2215)
- LXE multi-token CPU GEMV: dsx держит декодированные произведения в
  регистрах до 8 токенов, qfnx при 3+ строках декодирует 128-входовый
  блок в 4 KB L1 и считает 3×4 блоками; 8-токеновый вызов ~2.7× цены
  одного. https://github.com/lxe/inference-optimization/blob/main/techniques/cpu-kernels/multi-token-cpu-gemv-weight-decode-reuse.md
- lxe ggml k-quant/i-quant CPU kernels (расшифровка кодов/скейлов/знаков
  в регистрах, L1-кодбуки, maddubs/VNNI):
  https://github.com/lxe/inference-optimization/blob/main/techniques/cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md
- ik_llama.cpp (портируемые IQ-ядра, 1.35× на MoE-слое, issue #2849:
  decode throughput ∝ host bytes/token, refresh каждые 16 позиций +12%):
  https://github.com/Ch4kr4k/llama-abominated ,
  https://github.com/ikawrakow/ik_llama.cpp/issues/2849
- ggml IQ3_S PR #5829 (быстрее AVX2 dot, +PPL): это уже в основе ggml.
- **VNNI-ядра (PR 11446, llama VNNI) нам не подходят**: 5700G без
  `avx_vnni`. Полезны только AVX2-варианты (maddubs/madd, f16c, prefetch).
- bartowski PR #27402 (panel IQ kernels) — про большие батчи/prefill,
  не про наш decode-verify.

**Применимость.** Подсубъект `cpufast` уже тестирует gather/blend IQ3_S
(LMX_IQ3SG/LMX_IQ3SB) и потоки. Многотоковый путь у нас уже есть
(`experts_batch`/`dot_k_multi` для n>1), но стоит проверить, что CPU-миссы
в verify реально идут через него, а не через `experts_weighted` по одному
токену; и что декодирование веса IQ3_S переиспользуется между 3–4
токенами так же, как в PR #43. LCNU-эвикция — следующий дешёвый шаг.

---

## 4. Провал wall (~12 мс/ток) и dispatch/host overhead

**Симптом.** forward 30.3 мс/ток, GPU busy 18.2 мс, CPU experts 8.9 мс,
«other» 7.0 мс. 40 слоёв с синхронизациями/чтениями дают wall > max(GPU,
CPU) из-за границ слоёв, readback'ов и простоев GPU между слоями.

**Реализации:**
- llama.cpp Vulkan **capture & reuse command buffers** (PR #34011, release
  b13521): второй compute того же графа пишется в reusable command buffer,
  дальше replay; отключается `GGML_VK_DISABLE_GRAPHS=1`. Убирает
  per-dispatch host-запись (у llama.cpp 1805–1900 dispatch/ток, ~4 мс на
  зависимый dispatch: issue #10982).
  https://github.com/ggml-org/llama.cpp/releases/tag/b13521 ,
  https://github.com/ggml-org/llama.cpp/issues/10982
- Эпилог-фьюжн (PR #33412), fused MoE expert kernels (commit 66ec941,
  +5.6%), small-K K-quant matvec (PR #34261: Q6_K K=256 34.4→17.9 µs),
  Q6_K mul_mv (PR #36090), small-N coopmat2 q6_K (PR #35933).
- rdna3-qwen4-opt: batched single-dispatch MUL_MAT_ID (verify-окно одним
  dispatch), multi-token MTP verify fusions, zero-per-node-alloc graph
  optimize, слияние HC/RMS/mul-mat масштабов.
- In-graph MoE (см. §3): PR #34267/#33963 — CPU-доля промахов считается
  внутри графа, без разрыва графа и host sync на слой.
- Megakernel/end-state: https://boracode.ai/blog/agx-dispatch-tax — для
  нас ориентир на снижение числа зависимых dispatch и синхронизаций,
  а не обязательно один мегашейдер.

**Применимость.** Сначала замерить, что именно в 7.0 мс «other»: host
readback логитов/роутинга на каждый слой, `submit_wait`, fence/barrier,
запись push constants. Затем:
1) фиксированные decode-графы (dense/indexer/head) через command-buffer
   capture/replay — самое общее и безопасное;
2) батч verify-окна одним dispatch MUL_MAT_ID/эквивалентом;
3) убрать per-layer host readback роутинга: считать gate/softmax/top-k
   на GPU и держать routing на GPU (gpu_only_expert_routing), отдавать
   host'у только то, что реально нужно CPU для промахов;
4) слить мелкие op'ы (rmsnorm/ew/hc/gate).

---

## 5. Speculative decoding / acceptance

**Что у нас.** turbo-universal, acceptance 2.17/verify на 37.5K (2.55 на
8K), DFCK=4, голова драфтера 2.23 мс/ток (mviq6; цель `q6fast` ≤1.8),
Q4_K-веса драфтера (`draft4k`) освобождают ~125 слотов. `d2pass` отклонён.

**Реализации:**
- **Native MTP head Qwen4Exp** — самый сильный рычаг:
  https://github.com/apepojken/llama.cpp/commit/32af70900c.patch
  - в патче 7 фиксов spec на Qwen3.8-Flash-Next (recurrent rollback ring
    для GDN, PLE n-gram history rewind, отдельный draft context);
  - реализован native MTP head (`mtp.*` → отдельный GGUF, `--spec-type
    draft-mtp` / `draft-mtp` граф);
  - **комбайнер сохраняет hyper-connection residual streams раздельно**;
    если их схлопнуть, acceptance 0.87 → 0.47 (то есть вдвое хуже);
  - измерено: decode 23.6→49.1 t/s на shallow, 14.0→31.5 t/s на long;
    `--spec-draft-n-max 6` даёт acceptance 0.785.
  - У нас `blk.40`/`nextn`-путь в движке уже есть, но, по заметкам,
    в API-пути MTP не используется. **Проверить HC-потоки и включить
    env-gated A/B**: если наш MTP-комбайнер схлопывает HC, это объясняет
    низкий acceptance и может быть главным недостающим рычагом (меньше
    forward'ов на токен → до ~1.5–2× на forward-части). Дефолт
    `LMX_DRAFTER=turbo-universal` сохранить, тестировать флагом.
- Аналогичные подтверждения MTP/NextN: AtomicBot NEXTN.md (shared-model
  draft, 85–94% acceptance), Hf `EasiiX/Qwen3.8-Flash-Next-MTP-Strix-Halo-GGUF`
  (MTP +50% на 156K, ~85% acceptance), `quimmedes/Qwen3.8-Flash-Next-MTP-GGUF`
  (`--spec-type draft-mtp`, n-max 2 → 50–70% acceptance).
- EAGLE-3 / EAGLE-3.1: 1 decoder layer + fusion скрытых состояний,
  tree verify; EAGLE-3.1 заявлен до 2× acceptance length на длинном
  контексте (ROCm ATOM doc: 2.79 toks/fwd, 59.6% acceptance).
  Требует обученного под нашу модель драфтера; наш turbo-universal — это
  уже отдельный лёгкий драфтер, не EAGLE.
- Tree verification (EAGLE-2/3, DSpine/DSpine tree, Ocyroe):
  - DSpine + tree: +25% над chain (7.20× vs 5.75× на Qwen3-8B/H100),
    Ocyroe (arXiv 2612.26162): до 4.19× lossless, prefix/suffix tree
    attention, полезно на длинном контексте; код
    https://github.com/hzeng2000/Ocyroe ;
  - НО на гибридном GDN-таргете Qwen3.6-27B (SGLang) tree draft поднял
    accept length до ~3.35, но throughput остался нейтральным: стоимость
    построения дерева и проверки рекуррентных состояний съедает выигрыш
    (карточка Ex0bit/Qwen3.6-27B-PRISM-EAGLE3).
  - У Qwen4 тоже есть GDN/линейные слои, поэтому tree — низкий приоритет
    до проверки на нашем движке; требует branch-aware rollback GDN/HC.
- n-gram/copy-ahead: у нас уже есть `LMX_COPY`/NgramPool; отдельных
  больших выигрышей в литературе для уже-спекулятивного decode нет.

---

## 6. Prefill / длинный контекст (сопутствующий блокер)

При 37.5K prefill 184 с (204 tok/s); на 500K линейно это десятки минут
TTFT, что для OpenCode-сессии тоже критично.

- llama.cpp qwen4exp: chunked QSA prefill (LLAMA_QSA_CHUNK, слаййсы по
  256–1024 токена ограничивают mask/indexer-буферы) — D159 в
  llama.cpp-rdna-lab; sparse prefill FlashAttention (D151) на Vulkan/RDNA4.
- Indexer в prefill: fused GET_ROWS+LIGHTNING_INDEXER и coopmat prefill
  (synacktic fork), int8 dot (наш `idx_score8_q8` уже быстрее fp16 в
  1.55× по журналу, но конверсии i8→f32 остаются).
- Vulkan FA с head_size 256 в dense-режиме на qwen4exp медленнее SYCL
  ~3× (issue #34375) — но у нас свой attention; sparse prefill/row-list
  FA ограничивает работу top-k, а не всей длиной.
- LMCache-подобный prefix reuse может убрать повторный prefill между
  запросами OpenCode (у нас host KV + KVC уже кэширует блоки; отдельный
  prefix-cache по запросам — если понадобится).

---

## Сводка приоритетов

| Приоритет | Рычаг | Ожидание | Риск/условия |
|---|---|---|---|
| P0 | Замерить 220/384/500K с текущими дефолтами (indexer, kvcopy, CPU, acceptance) | база для решений | короткий GPU-прогон под flock |
| P0 | Native MTP head с раздельными HC-потоками (env-gated A/B, дефолт не менять) | acceptance 0.5→0.8+, forward'ов меньше в ~1.5–2× | проверить parity/качество; наш nextn-путь |
| P1 | Indexer q8/int8-dot + меньше конверсий; оптимизация topk-пайплайна | −2–4× на idx на 500K | квантование q-вектора → parity; MLI только после качества |
| P1 | MoE-эвикция LCNU/lcnu_p (вместо counts/MiB) | меньше CPU-миссов | lossless при lam=0; проверить bias-путь |
| P1 | CPU IQ3_S AVX2 (cpufast) + multi-token verify | CPU 8.9→~5–6 мс | AVX2-only, tests/parity |
| P1 | q6fast (голова драфтера ≤1.8 мс), draft4k (+125 слотов) | −1 мс/ток, hit rate ↑ | ждём отчёты |
| P2 | Command-buffer capture/replay, батч verify-MUL_MAT_ID, GPU-routing без host sync | «other» 7 мс ↓ | крупнее по коду, нужен профиль 7 мс |
| P2 | Tree spec / EAGLE-3.1 / sparse prefill | зависит от GDN-стоимости | на GDN tree часто нейтрален; нужен обученный EAGLE-драфтер |
| Не делать | VNNI-ядра, lossy KV-квант, LMCache как per-token, d2pass, ProMoE/SiDA без обучения | — | 5700G без VNNI; качество; уже отклонено |

---

## Проверка находок на нашем коде (30.12.2026, после исследования)

### scout-idx → LMX_IDX_DP4A (ветка main, коммит `3e9e51b`, default OFF)

- RTX 2060 / Vulkan 1.4 / 620.73.04: `shaderIntegerDotProduct=true`,
  `integerDotProduct4x8BitPackedSignedAccelerated=true`, glslang 16.6.0
  компилирует `GL_EXT_integer_dot_product` (`dotPacked4x8EXT`).
- Реализованы `idx_prep_dp` (int8-упаковка q по 32 dims + f32 scales) и
  `idx_score*_q8dp` (packed 4×8 dotPacked4x8EXT), новый scratch `iq8`,
  пайплайны в build.rs/gpu.rs. Флаг `LMX_IDX_DP4A=1` (требует KBLK_Q8,
  dot8, ihd<=256).
- GPU-тест `idx_dp4a_tests::idx_dp4a_prep_and_score_match_cpu_reference`
  (`--ignored`, под flock): prep-упаковка и все 4 score-варианта (TOK
  1/2/4/8) совпадают с CPU-эталоном; точность внутри одного шага
  квантования (первая ошибка — двойной `si*8` в `DQ_QW`, исправлена).
- Замер 8K (`prof8k.py`, DP4A off vs on): decode `idx_score4` 46.1→33.4
  мкс, `idx_score8` 67.2→59.4, `idx_score2` 84.6→64.8, `idx_score` 31.6→28.9;
  суммарно по стадии idx ~−0.05 мс/ток при 8K (шум в tok/s 30.6 vs 30.7).
  Вывод: ядро упирается не только в ALU (память/оверхед), на 500K выигрыш
  по score ожидается ~20–30%, но примерно половина стоимости idx — это
  `itopk_*` (radix top-k), которую DP4A не трогает. Качество: q-вектор
  квантуется в int8 (≈0.1–0.2% ошибки score), возможны перестановки на
  границе top-512; поэтому флаг НЕ включать в дефолты без quality A/B.

### scout-mtp → проверка nextn/HC (исправление гипотезы)

- **Гипотеза «наш MTP-комбайнер схлопывает HC» не подтвердилась.**
  `gmodel.rs:2215–2326` (`mtp_step`) держит `dm.s=4` HC-потока раздельно:
  `cat[s] = [en, hn[s]]` (или `[hn[s], en]` при `LMX_MTP_HFIRST`),
  `nextn.eh_proj` (4096×2048) — слитые `fc_hidden|fc_embd` варианта B;
  `hc_combine`/`hc_write` в `hc_combine.comp`/`hc_write.comp` совпадают с
  патчем `32af70900c` математически.
- В нашем GGUF **есть** `blk.40.*` (30 тензоров nextn уже в шарде):
  `LMX_MTP=<тот же gguf> lmx-engine generate ...` печатает
  `attached 30 MTP tensors` (проверено с LMX_CPU=1).
- Но MTP-путь живёт только в CLI (`main.rs::spec_decode`, один шаг
  `[a,d]`); `runtime.rs`/`api.rs` его не вызывают, `Model::attach` в API
  не выполняется, `ck_slots` привязан к turbo-драфтеру, `mtp_step` не
  отдаёт `h_nextn` (`xm`) для цепочки n_max>1, нет отдельного draft-KV
  слоя 40 и валидации позиции (`LMX_MTP_SHIFT`). `runtime.rs:845`
  отфильтровывает `mtp-*.gguf` как веса.
- Следующий шаг (env-gated `LMX_MTP_API`, default off): вызвать
  `Model::attach(LMX_MTP)` в `runtime.rs::load`, развязать `draft`/`ck_slots`,
  добавить `spec_once_mtp` с цепочкой через `h_nextn` и rollback; A/B
  acceptance/tok/s и идентичность выходов против plain/turbo.

### cpufast → влит (merge `1b42d40`, `kernels.rs`)

- `iq_dot!` now generates base/u2/dispatch; 2-superblock unroll при N≤2
  (`LMX_IQU2=0` отключает), 5 i-quant типов; IQ4_XS исключён (регресс).
- 115 тестов, хеши `LMX_EXPBENCH`/`LMX_EXPHASH` bit-exact с базой;
  выигрыш `experts_weighted` 4–10%, `experts_batch` до −12% (1×2);
  CPU-only decode в шуме. Потоки: 7/8/12/16 без устойчивого выигрыша,
  дефолт 7 оставлен. AVX2-only (VNNI на 5700G нет — подтверждено
  /proc/cpuinfo).

### draft4k → влит (merge `5104235`, default OFF)

- `LMX_DRAFT_Q4=1`: Q4_K (q4kg) для 2D-весов драфтера 2048/6144;
  `fc.weight` (2048×10240) остаётся q8.
- VRAM драфтера 418→284 МБ (−134 МБ), gpu slots в A/B не выросли
  (бюджет кэша режется шагом 384 МБ до `attach_drafter`; нужно менять
  порядок/шаг, чтобы превратить 134 МБ в ~+90 слотов).
- `dedup_parity.py` greedy EQUAL байт-в-байт; acceptance не просел
  (1.87→2.04 на 7.7K, 5.00→5.00 на dedup); tok/s в пределах шума/лучше.
  Ошибка Q4_K roundtrip на BF16 ~7.7% L2 — ожидаемо для 4 бит, поэтому
  флаг не включать по умолчанию без более широкого quality/acceptance A/B.

### q6fast

- В работе (`mviq6.glsl` + выбор пайплайнов в gpu.rs): цель — ускорить
  Q6_K output head (`mviq6`, в 8K профиле 2.26 мс/ток, крупнейшая
  одиночная статья dense_mv 6.22 мс/ток). Ждём отчёт.

**Ключевые ссылки** (полный список в разделах выше): qwen4exp
gather/row-list/radix — llama.cpp 50d50ba, PR 33007, PR 28032, PR 34442,
PR 34174; форки — Theblackcat98/rdna3-qwen4-opt, synacktic/llama.cpp,
MrLordCat/llama.cpp-rdna-lab, Drenlin/llama.cpp_rdna2-vulkan-tune;
MTP — apepojken/llama.cpp 32af70900c; MoE — EfficientMoE/MoE-Infinity
research/recommendations.md + prefetch_eviction_study.md; CPU —
lxe/inference-optimization, stratat.com/en/pulls/43 и /2215;
MLI — arXiv:2611.03768; IndexCache — arXiv:2603.12201.
