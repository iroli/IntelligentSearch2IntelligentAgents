"""Сданные рецензии и ответ авторов."""


def ready(reviews, reply):
    return len(set(reviews)) >= 2 and reply is True


def run():
    assert not ready(["r1", "r2"], False)
    assert ready(["r1", "r2"], True)
    assert not ready(["r1", "r1"], True)
    assert not ready([], True)
    assert not ready(["r1", "r2"], None)
    assert not ready(["r1", "r2"], "нет")
    print("P6 до получения ответа — отложить, после — пункт 6.5 выполнен.")
    print("Повторная запись одной рецензии не увеличивает их число.")
