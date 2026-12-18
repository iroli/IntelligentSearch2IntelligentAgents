"""Разбор вики-разметки MediaWiki без сторонних библиотек: шаблоны, ссылки, карточки, очистка текста."""
import re


def find_close(text, start, open_="{{", close="}}"):
    """Позиция сразу после парной закрывающей скобки для открывающей в позиции start."""
    depth, i = 0, start
    while i < len(text) - 1:
        if text.startswith(open_, i):
            depth += 1
            i += 2
        elif text.startswith(close, i):
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    return len(text)


def split_top(body, sep="|"):
    """Разделить по sep только на верхнем уровне вложенности {{ }} и [[ ]]."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(body):
        two = body[i:i + 2]
        if two in ("{{", "[["):
            depth += 1
            cur.append(two)
            i += 2
        elif two in ("}}", "]]"):
            depth -= 1
            cur.append(two)
            i += 2
        elif body[i] == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
            i += 1
        else:
            cur.append(body[i])
            i += 1
    parts.append("".join(cur))
    return parts


def templates(text):
    """Шаблоны верхнего уровня: список (имя, {параметр: значение}, начало, конец)."""
    out, i = [], 0
    while True:
        i = text.find("{{", i)
        if i < 0:
            return out
        j = find_close(text, i)
        body = text[i + 2:j - 2]
        parts = split_top(body)
        name = parts[0].strip()
        params, n = {}, 0
        for p in parts[1:]:
            if "=" in p and not p.lstrip().startswith("[["):
                k, v = p.split("=", 1)
                params[k.strip().lstrip("|").strip()] = v.strip()
            else:
                n += 1
                params[str(n)] = p.strip()
        out.append((name, params, i, j))
        i = j


LINK = re.compile(r"\[\[([^\]\[|#]*)(?:#[^\]\[|]*)?(?:\|((?:[^\]\[]|\[\[[^\]]*\]\])*))?\]\]")
NS_SKIP = re.compile(r"^\s*:?\s*(Файл|File|Изображение|Image|Категория|Category|Шаблон|Template|[a-z]{2}(-[a-z]+)?|zh|pt-br)\s*:", re.I)


def link_targets(text):
    """Цели вики-ссылок в основном пространстве имён, в порядке появления."""
    out = []
    for m in LINK.finditer(text):
        t = m.group(1).strip()
        if t and not NS_SKIP.match(t):
            out.append(t[0].upper() + t[1:])
    return out


def strip_files(text):
    """Убрать [[Файл:…]] с вложенными ссылками в подписи, категории и межъязыковые ссылки."""
    out, i = [], 0
    while True:
        j = text.find("[[", i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        k = find_close(text, j, "[[", "]]")
        inner = text[j + 2:k - 2]
        out.append(text[i:j])
        if not NS_SKIP.match(inner):
            out.append(text[j:k])
        i = k


KEEP_TEXT = {"lang-en": lambda p: "(англ. " + p.get("1", "") + ")", "Lang-en": lambda p: "(англ. " + p.get("1", "") + ")",
             "s": lambda p: p.get("1", ""), "nobr": lambda p: p.get("1", "")}


def strip_templates(text):
    """Убрать шаблоны; у немногих оставить содержимое. Цитаты из книг ({{Цитата}}) убираются целиком."""
    out, last = [], 0
    for name, params, a, b in templates(text):
        out.append(text[last:a])
        key = name.split(":")[-1].strip()
        if key in KEEP_TEXT:
            out.append(KEEP_TEXT[key](params))
        last = b
    out.append(text[last:])
    return "".join(out)


def plain(text):
    """Вики-разметка в простой текст."""
    t = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    t = re.sub(r"<ref[^>/]*/>", "", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    t = re.sub(r"<gallery.*?</gallery>", "", t, flags=re.S | re.I)
    t = re.sub(r"\{\|.*?\|\}", "", t, flags=re.S)                 # таблицы
    t = strip_templates(t)
    t = strip_files(t)
    t = LINK.sub(lambda m: (m.group(2) or m.group(1)).strip(), t)
    t = re.sub(r"\[https?://\S+ ([^\]]+)\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\]", "", t)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"'''''|'''|''", "", t)
    t = re.sub(r"^[*#:;]+\s*", "", t, flags=re.M)
    t = re.sub(r"&nbsp;|&#160;", " ", t)
    t = re.sub(r"&mdash;", "—", t)
    t = re.sub(r"&middot;", "·", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" +([,.;:!?])", r"\1", t)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"\n\s*\n+", "\n\n", t)
    return t.strip()


def sections(text):
    """Разделы статьи: список (заголовок, текст); вводная часть получает заголовок ''."""
    parts = re.split(r"^(={2,6})\s*(.*?)\s*\1\s*$", text, flags=re.M)
    out = [("", parts[0])]
    for k in range(1, len(parts), 3):
        out.append((parts[k + 1].strip(), parts[k + 2]))
    return out


def infobox(text):
    """Первый шаблон статьи как карточка: (имя, параметры) или (None, {})."""
    s = text.lstrip()
    lead = re.match(r"(\{\{(?:Цитата|цитата|Цитата2|цитата2|Заготовка|Спойлеры[^}]*|СпойлерыФТ|ИС|неоднозначность)[^{}]*(?:\{\{[^{}]*\}\}[^{}]*)*\}\}\s*)+", s)
    if lead:
        s = s[lead.end():]
    ts = templates(s)
    if not ts or ts[0][2] > 5:
        return None, {}
    return ts[0][0].strip(), ts[0][1]


def field_links(value):
    """Ссылки и простые значения поля карточки: список строк."""
    targets = link_targets(value)
    if targets:
        return targets
    v = plain(value)
    return [x.strip() for x in re.split(r"[\n,;]+", v) if x.strip()]
