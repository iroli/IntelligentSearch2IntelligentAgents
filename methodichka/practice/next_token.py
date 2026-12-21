"""Глава 11. Вычислить распределение на выходе модели для ровно одного префикса."""
from argparse import ArgumentParser
import gzip
import json
from math import exp, fsum
from pathlib import Path
import struct
from agent_tokens import ROOT, read

EXAMPLES = ("дом", "Гарри Поттер взял волшебную палочку", "Harry Potter took his magic wand",
            "Harry Potter raised his magic", " wand", "wand")
TEMPS = (.5, 1., 1.5)


def probability(z, i, temp):
    if not 0 < temp or not 0 <= i < len(z):
        raise ValueError("Нужны положительная температура и индекс выхода")
    top = max(z)
    return exp((z[i]-top)/temp) / fsum(exp((v-top)/temp) for v in z)


def repeat(directory=ROOT):
    info = read("next", directory)
    with gzip.open(directory / "next.f32.gz", "rb") as f:
        z = struct.unpack(f'<{info["outputs"]}f', f.read())
    i = info["ids"][" wand"][0]
    assert z[i] == max(z) and i != info["ids"]["wand"][0]
    assert tuple(map(len, (info["ids"][s] for s in EXAMPLES))) == (2, 18, 6, 5, 1, 1)
    print("Номер", i, "выходов", len(z), "токенов с учётом добавленных", info["tokenizer"])
    vals = [probability(z, i, t) for t in TEMPS]
    print("P(' wand')", dict(zip(TEMPS, vals)), "без пробела при T=1", probability(z, info["ids"]["wand"][0], 1))
    # Только для этой версии словарь занимает начальный отрезок индексов.
    in_vocab = z[:info["tokenizer"]]
    print("После исключения выходов без токена", {t: probability(in_vocab, i, t) for t in TEMPS})
    return info, vals


def forward(model_path, precision="float32", attention="sdpa"):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    t = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    assert set(t.get_vocab().values()) == set(range(len(t)))
    m = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, use_safetensors=True,
                                           trust_remote_code=False, attn_implementation=attention,
                                           torch_dtype=getattr(torch, precision)).eval()
    ids = {s: t.encode(s, add_special_tokens=False) for s in EXAMPLES}
    with torch.no_grad():
        logits = m(input_ids=torch.tensor([ids[EXAMPLES[3]]]), use_cache=False).logits[0, -1]
    assert torch.isfinite(logits).all()
    info = dict(ids=ids, pieces={s: [t.decode([i]) for i in seq] for s, seq in ids.items()},
                outputs=len(logits), tokenizer=len(t), vocab=t.vocab_size, parameters=m.num_parameters(),
                layers=m.config.num_hidden_layers, heads=m.config.num_attention_heads,
                kv_heads=m.config.num_key_value_heads, positions=m.config.max_position_embeddings,
                torch=str(torch.__version__), transformers=transformers.__version__,
                precision=precision, attention=attention)
    return info, logits.tolist()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", type=Path, help="локальная папка Qwen2.5-0.5B, версия 060db64")
    p.add_argument("--out", type=Path, help="отдельный каталог для нового расчёта")
    p.add_argument("--precision", choices=["float32", "bfloat16", "float16"], help="формат весов")
    p.add_argument("--attention", choices=["sdpa", "eager"], help="реализация внимания")
    args = p.parse_args()
    if not args.model:
        if args.out or args.precision or args.attention:
            p.error("Для нового расчёта укажите папку модели")
        repeat()
        return
    info, z = forward(args.model, args.precision or "float32", args.attention or "sdpa")
    print(json.dumps(info, ensure_ascii=False))
    i = info["ids"][" wand"][0]
    assert z[i] == max(z)
    probs = [probability(z, i, t) for t in TEMPS]
    print("Новый расчёт", probs)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out/"next.json").open("x", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
            f.write("\n")
        with (args.out/"next.f32.gz").open("xb") as f:
            f.write(gzip.compress(struct.pack(f"<{len(z)}f", *z), mtime=0))
        repeat(args.out)
    else:
        ref, old = repeat()
        assert all(info[k] == ref[k] for k in ref if k not in ("torch", "transformers"))
        print("Максимальная разница", max(abs(a-b) for a, b in zip(probs, old)))


if __name__ == "__main__":
    main()
