"""Дополнительный опыт с Pellet. Рабочая конфигурация указана в README."""
from pathlib import Path
from owlready2 import (World, close_world, sync_reasoner_pellet, destroy_entity,
                       OwlReadyInconsistentOntologyError, sync_reasoner_hermit, OwlReadyJavaError)
from ch01 import layers, links


def check_datatype(path):
    """Воспроизводим ограничение версии HermiT в отдельной копии."""
    data = World()
    onto = data.get_ontology(path.as_uri()).load(only_local=True)
    try:
        sync_reasoner_hermit(data, infer_property_values=True, debug=0)
    except OwlReadyJavaError as exc:
        if "UnsupportedDatatypeException" not in str(exc) or "XMLSchema#date" not in str(exc):
            raise
        print("HermiT из этого комплекта не поддерживает xsd:date. Это результат проверки типа.")
    else:
        print("HermiT завершила вывод. Число зависимостей R65", len(onto.R65.зависит_от))
    finally:
        data.close()


def demonstrate():
    path = Path(__file__).resolve().parent / "data" / "review.owl"
    check_datatype(path)
    world = World()
    onto = world.get_ontology(path.as_uri()).load(only_local=True)

    def infer():
        with onto:
            sync_reasoner_pellet(world, infer_property_values=True, debug=0)

    assert len(onto.R65.зависит_от) == 4
    assert len(list(onto.classes())) == 12
    assert len(list(onto.Рецензент.instances())) == 6
    infer()
    expected = {v for layer in layers(links(), "R65") for v in layer}
    assert {v.name for v in onto.R65.зависит_от} == expected
    assert [p.name for p in onto.Статья.instances() if onto.R62 in p.нарушает] == ["P3"]
    assert {onto.Объект, onto.Положение, onto.Требование} <= set(onto.R65.INDIRECT_is_a)
    assert not list(onto.БазовоеПоложение.instances())
    print("Зависимости R65", sorted(expected))
    print("Требование R62 нарушает P3. Базовые положения пока не выведены.")
    with onto:
        for code in ("S01", "S02"):
            close_world(onto[code], Properties=[onto.зависит_от])
    infer()
    assert {p.name for p in onto.БазовоеПоложение.instances()} == {"S01", "S02"}
    print("После замыкания базовые положения — S01 и S02.")
    with onto:
        error = onto.Рецензия("рец_P9_ошибка")
        error.на_статью = onto.P8
        error.рецензент = onto.ФИЦ_ИУ
    try:
        infer()
    except OwlReadyInconsistentOntologyError:
        print("Временная запись вызвала противоречие.")
    else:
        raise AssertionError("ожидалось противоречие")
    finally:
        destroy_entity(error)
    infer()
    print("После удаления записи противоречия нет. Исходный файл не менялся.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Запустите без -O")
    demonstrate()
