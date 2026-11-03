"""Every training uses config.learning_rate (until 2026-10-20 a hard-coded Adam lr of 1e-4)."""
import torch

from radiomics_saliency import config, training


def test_train_model_uses_the_configured_learning_rate(monkeypatch):
    seen = []

    class Stop(Exception):
        pass


    def fake_adam(params, lr):
        seen.append(lr)
        raise Stop

    monkeypatch.setattr(training.torch.optim, 'Adam', fake_adam)
    trainer = training.ModelTrainer.__new__(training.ModelTrainer)
    trainer.class_weights = None
    trainer.model = torch.nn.Linear(2, 2)
    for lr in (1e-4, 3e-5):
        monkeypatch.setattr(config, 'learning_rate', lr)
        try:
            trainer.train_model()
        except Stop:
            pass
    assert seen == [1e-4, 3e-5]


def test_default_is_the_original_value():
    import importlib
    fresh = importlib.reload(config)
    assert fresh.learning_rate == 1e-4
