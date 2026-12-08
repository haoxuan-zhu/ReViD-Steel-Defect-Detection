"""Keep the queue discrete; only the detector uses exponential averaging."""
from rfdetr.training.callbacks.ema import RFDETREMACallback


class QueryEMA(RFDETREMACallback):
    def _update_ema_for_step(self, pl_module, global_step):
        super()._update_ema_for_step(pl_module, global_step)
        if self._average_model is not None:
            self._average_model.module.query_memory.load_state_dict(pl_module.query_memory.state_dict(), strict=True)
