"""A saved case opens again with the same inputs and the same result."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import app
from calcsheet.gui import MainWindow, QApplication


def test_save_and_open(tmp_path):
    keep = QApplication.instance() or QApplication([])
    window = MainWindow("Test", app.CALCULATORS)
    window.select(1)
    field = next(f for f in app.CALCULATORS[1].fields if f.kind == "number")
    window.widgets[field.key].setText(f"{float(field.default) * 1.1:g}")
    window.solve()
    inputs, result, file = window.raw(), window.output.toPlainText(), tmp_path / "case.json"
    window.save_case(str(file))
    window.select(0)
    window.open_case(str(file))
    assert window.calc is app.CALCULATORS[1] and window.raw() == inputs and window.output.toPlainText() == result
    file.write_text("[]")
    window.open_case(str(file))
    assert window.error.text()
    assert keep


def test_every_example_fills_the_form_and_has_an_answer():
    keep = QApplication.instance() or QApplication([])
    window = MainWindow("Test", app.CALCULATORS)
    for index, tool in enumerate(app.CALCULATORS):
        for number, (name, inputs) in enumerate(tool.examples, 1):
            window.select(index)
            window.use_example(number)
            window.solve()
            assert not window.error.text() and window.result, (name, window.error.text())
            assert all(window.raw()[k] == v for k, v in inputs.items()), name
    assert keep


def test_no_big_empty_place_between_the_boxes():
    keep = QApplication.instance() or QApplication([])
    window = MainWindow("Test", app.CALCULATORS)
    window.resize(1320, 1000)
    window.show()
    for index in range(len(app.CALCULATORS)):
        window.select(index)
        keep.processEvents()
        boxes = sorted((w.mapTo(window, w.rect().topLeft()).y(), w.height()) for w in window.widgets.values())
        assert all(b[0] - (a[0] + a[1]) < 60 for a, b in zip(boxes, boxes[1:])), app.CALCULATORS[index].name
    window.close()
