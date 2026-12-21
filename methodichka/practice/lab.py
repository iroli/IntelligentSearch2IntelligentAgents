"""Короткие проверки к пособию. Запуск из любого каталога без сети и ключей."""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("chapter", nargs="?", default="all",
                        help="номер главы, 0 для введения, 16 для заключения, all для всех")
    options = parser.parse_args()
    choices = sorted(int(p.stem[2:]) for p in ROOT.glob("ch[0-9][0-9].py"))
    if options.chapter == "all":
        selected = choices
    elif options.chapter.isdecimal() and int(options.chapter) in choices:
        selected = [int(options.chapter)]
    else:
        parser.error("доступные номера — " + ", ".join(map(str, choices)))
    if not __debug__:
        parser.error("для самопроверки запустите без флага -O")
    for n in selected:
        lesson = import_module(f"ch{n:02}")
        print(f"\n{n:02d}  {lesson.__doc__}")
        lesson.run()
    print(f"\nПроверки пройдены. Разделов — {len(selected)}.")


if __name__ == "__main__":
    main()
