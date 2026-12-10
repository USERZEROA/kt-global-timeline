# Changes to pyKT 0.0.38

The experiments use pyKT 0.0.38 (https://github.com/pykt-team/pykt-toolkit, MIT license), installed from source, with three one-line changes. None of them changes a model or the data split; two are needed for pandas' string dtype and one moves batches to the GPU.

1. `pykt/models/que_base_model.py`, `QueBaseModel.batch_to_device`: the question-level loader returns CPU tensors, so the first line of the method becomes

   ```python
   dcur = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in data.items()}
   ```

2. `pykt/preprocess/algebra2005_preprocess.py`:

   ```python
   curdf["First Transaction Time"] = curdf["First Transaction Time"].apply(lambda t: change2timestamp(t))
   ```

3. `pykt/preprocess/bridge2algebra2006_preprocess.py`:

   ```python
   df["First Transaction Time"] = df["First Transaction Time"].apply(lambda t: change2timestamp(t))
   ```

The arms are registered in `pykt-toolkit/configs/data_config.json` by `splits/add_arm_configs.py`. Each entry is a copy of the base dataset's entry with a new `dpath`.
