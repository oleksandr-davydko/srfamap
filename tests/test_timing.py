"""[timing] lines the grid scripts collect from the run logs."""
from radiomics_saliency.timing import report, timed


def test_report_format(capsys):
    report('step train', 12.345, '120 epochs, selected 111')
    assert capsys.readouterr().out == '[timing] step train 12.3s (120 epochs, selected 111)\n'


def test_timed_reports_even_on_error(capsys):
    try:
        with timed('metrics SMM'):
            raise RuntimeError('boom')
    except RuntimeError:
        pass
    out = capsys.readouterr().out
    assert out.startswith('[timing] metrics SMM ') and out.endswith('s\n')
