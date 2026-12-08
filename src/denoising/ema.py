"""Keep the queue discrete; only the detector uses exponential averaging."""
# 模块说明：检测器参数按 EMA 更新；离散的查询记忆队列直接复制，避免对计数和游标做平均。
from rfdetr.training.callbacks.ema import RFDETREMACallback


class QueryEMA(RFDETREMACallback):
    def _update_ema_for_step(self, pl_module, global_step):
        super()._update_ema_for_step(pl_module, global_step)
        if self._average_model is not None:
            self._average_model.module.query_memory.load_state_dict(pl_module.query_memory.state_dict(), strict=True)
