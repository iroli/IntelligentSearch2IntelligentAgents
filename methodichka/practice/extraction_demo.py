"""Два прохода по главе шестой «Евгения Онегина». Сервис на 127.0.0.1, без внешнего API."""
import argparse

from ch01 import rows
from local_llm import Run, add_model_options

SYSTEM = ("Выпиши только сведения из приведённых строф романа «Евгений Онегин». "
          "Именуй героев, места и события в именительном падеже. "
          "Верни JSON. В names перечисли имена, в facts запиши тройки. "
          "s означает субъект, p связь, o объект. Записывай «событие, участник, герой», "
          "«письмо, автор, герой», «герой, секундант, дуэлянт», «следствие, следует, причина», "
          "«причина, привелоК, следствие». Не придумывай имена, не добавляй догадок. "
          "Если сведений нет, верни пустые списки.")
PREDICATES = ("участник место привелоК следует автор адресат секундант слуга друг жених муж "
              "живёт сестра няня мать дядя ответНа другое").split()
NAME = {"type": "string"}
FACT = {"type": "object", "properties": {"s": NAME, "p": {"enum": PREDICATES}, "o": NAME},
        "required": ["s", "p", "o"], "additionalProperties": False}
SCHEMA = {"type": "object",
          "properties": {"names": {"type": "array", "items": NAME, "maxItems": 10},
                         "facts": {"type": "array", "items": FACT, "maxItems": 8}},
          "required": ["names", "facts"], "additionalProperties": False}


def batches():
    text = {r["id"]: r["текст"].replace(" / ", "\n")
            for r in rows("onegin_stanzas.csv") if r["id"].startswith("6.")}
    names = list(text)
    return {"+".join(names[i:i+2]): "\n\n".join(k + "\n" + text[k] for k in names[i:i+2])
            for i in range(0, len(names), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_options(parser)
    args = parser.parse_args()
    units = batches()
    run = Run(args, "extract-6", units)
    for key, text in units.items():
        first = run.ask(key + "/1", SYSTEM, text, limit=480, schema=SCHEMA)
        second = (text + "\n\nУже выписано из этих строф\n" + first +
                  "\nДобавь только пропущенные имена и связи. Не повторяй предыдущих.")
        run.ask(key + "/2", SYSTEM, second, limit=480, schema=SCHEMA)


if __name__ == "__main__":
    main()
