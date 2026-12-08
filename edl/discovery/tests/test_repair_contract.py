import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "third_party/aira-evo/src/dojo/solvers/evo/repair_contract.py"
SPEC = importlib.util.spec_from_file_location("repair_contract", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
inspect_repair_contract = MODULE.inspect_repair_contract


class RepairContractTests(unittest.TestCase):
    def fields(self, result):
        return {field for issue in result["issues"] for field in issue["fields"]}

    def test_empty_and_markdown_candidates_are_not_executable_python(self):
        for code in ["", "markdown", "```python\nx = 1\n```", "pass", '"only a description"', "...", "return 1", "break"]:
            with self.subTest(code=code):
                result = inspect_repair_contract("x = 1", code, "name_error")
                self.assertFalse(result["candidate_valid"])
                self.assertEqual(result["status"], "invalid_candidate")

    def test_nomad_missing_import_is_a_local_fix(self):
        parent = "model = lgb.LGBMRegressor(learning_rate=0.05)\nmodel.fit(X, y)"
        result = inspect_repair_contract(parent, "import lightgbm as lgb\n" + parent, "name_error")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["issues"], [])

    def test_taxi_read_error_does_not_authorize_hyperparameter_changes(self):
        parent = "params = {'learning_rate': 0.05}\nn_clusters = 100\nlgb.train(params, train, num_boost_round=3000)"
        candidate = "params = {'learning_rate': 0.1}\nn_clusters = 80\nlgb.train(params, train, num_boost_round=2000)"
        result = inspect_repair_contract(parent, candidate, "value_error", "No objects to concatenate")
        self.assertEqual(self.fields(result), {"learning_rate", "n_clusters", "num_boost_round"})
        self.assertTrue(result["candidate_valid"])

    def test_ranzcr_oom_allows_batch_and_resolution_not_folds(self):
        parent = "BATCH_SIZE=48\nIMG_SIZE=512\nN_FOLDS=5\nN_EPOCHS=4"
        candidate = "BATCH_SIZE=16\nIMG_SIZE=384\nN_FOLDS=3\nN_EPOCHS=3"
        result = inspect_repair_contract(parent, candidate, "out_of_memory")
        self.assertEqual(set(result["allowed_resource_changes"]), {"batch_size", "image_size"})
        self.assertEqual(self.fields(result), {"folds", "epochs"})

    def test_named_constant_uses_do_not_hide_ranzcr_parameter_changes(self):
        uses = "\nloader=DataLoader(data, batch_size=BATCH_SIZE)\ncv=GroupKFold(n_splits=N_FOLDS)\nmodel=Model(lr=LR)"
        parent = "BATCH_SIZE=48\nN_FOLDS=5\nLR=0.05" + uses
        candidate = "BATCH_SIZE=16\nN_FOLDS=3\nLR=0.1" + uses
        result = inspect_repair_contract(parent, candidate, "out_of_memory")
        self.assertEqual(result["allowed_resource_changes"], ["batch_size"])
        self.assertEqual(self.fields(result), {"folds", "learning_rate"})

    def test_training_timeout_allows_reducing_iterations_only(self):
        parent = "epochs=8\nmodel.fit(X, y, num_boost_round=3000)\nlearning_rate=0.05"
        candidate = "epochs=3\nmodel.fit(X, y, num_boost_round=1000)\nlearning_rate=0.1"
        result = inspect_repair_contract(parent, candidate, "timeout")
        self.assertEqual(set(result["allowed_resource_changes"]), {"epochs", "num_boost_round"})
        self.assertEqual(self.fields(result), {"learning_rate"})
        result = inspect_repair_contract("epochs=3", "epochs=8", "timeout")
        self.assertEqual(self.fields(result), {"epochs"})

    def test_network_failure_does_not_authorize_training_reduction(self):
        result = inspect_repair_contract("epochs=8", "epochs=3", "network_error", "download connection timed out")
        self.assertEqual(self.fields(result), {"epochs"})

    def test_early_stopping_can_move_from_fit_to_constructor(self):
        parent = "model = XGBRegressor()\nmodel.fit(X, y, eval_set=[(vx, vy)], early_stopping_rounds=50)"
        candidate = "model = XGBRegressor(early_stopping_rounds=50)\nmodel.fit(X, y, eval_set=[(vx, vy)])"
        result = inspect_repair_contract(parent, candidate, "type_error", "unexpected keyword argument early_stopping_rounds")
        self.assertEqual(result["issues"], [])

    def test_early_stopping_can_migrate_to_callback(self):
        parent = "model.fit(X, y, eval_set=[(vx, vy)], early_stopping_rounds=50)"
        candidate = "model.fit(X, y, eval_set=[(vx, vy)], callbacks=[xgb.callback.EarlyStopping(rounds=50)])"
        self.assertEqual(inspect_repair_contract(parent, candidate, "type_error")["issues"], [])

    def test_nomad_deleting_early_stopping_and_eval_set_gets_feedback(self):
        parent = "model.fit(X, y, eval_set=[(vx, vy)], callbacks=[xgb.callback.EarlyStopping(rounds=50)])"
        candidate = "model.fit(X, y)"
        result = inspect_repair_contract(parent, candidate, "type_error", "unexpected keyword argument callbacks")
        self.assertEqual(self.fields(result), {"early_stopping", "evaluation_data"})

    def test_real_multimodel_nomad_controls_are_checked_per_receiver(self):
        shared = "m_lgb=LGBMRegressor()\nm_lgb.fit(X,y,eval_set=[(vx,vy)],callbacks=[lgb.early_stopping(50)])\n"
        parent = shared + "m_xgb=XGBRegressor()\nm_xgb.fit(X,y,eval_set=[(vx,vy)],callbacks=[xgb.callback.EarlyStopping(rounds=50)])"
        candidate = shared + "m_xgb=XGBRegressor()\nm_xgb.fit(X,y)"
        result = inspect_repair_contract(parent, candidate, "type_error")
        self.assertEqual(self.fields(result), {"early_stopping", "evaluation_data"})

    def test_same_receiver_name_in_other_function_does_not_mask_removal(self):
        shared = "def first(model):\n    model.fit(X,y,eval_set=[(vx,vy)],early_stopping_rounds=50)\n"
        parent = shared + "def second(model):\n    model.fit(X,y,eval_set=[(vx,vy)],early_stopping_rounds=50)"
        candidate = shared + "def second(model):\n    model.fit(X,y)"
        self.assertEqual(self.fields(inspect_repair_contract(parent, candidate, "type_error")), {"early_stopping", "evaluation_data"})

    def test_multimodel_constructor_migration_still_preserves_controls(self):
        shared = "m_lgb=LGBMRegressor()\nm_lgb.fit(X,y,eval_set=[(vx,vy)],callbacks=[lgb.early_stopping(50)])\n"
        parent = shared + "m_xgb=XGBRegressor()\nm_xgb.fit(X,y,eval_set=[(vx,vy)],early_stopping_rounds=50)"
        candidate = shared + "m_xgb=XGBRegressor(early_stopping_rounds=50)\nm_xgb.fit(X,y,eval_set=[(vx,vy)])"
        self.assertEqual(inspect_repair_contract(parent, candidate, "type_error")["issues"], [])

    def test_dynamic_receiver_cannot_establish_removed_controls(self):
        parent = "models[index].fit(X,y,eval_set=[(vx,vy)],early_stopping_rounds=50)"
        candidate = "models[index].fit(X,y)"
        result = inspect_repair_contract(parent, candidate, "type_error")
        self.assertEqual(result["issues"], [])
        self.assertTrue({"early_stopping", "evaluation_data"}.issubset(result["uncompared_fields"]))

    def test_external_callback_in_container_is_uncompared_not_removed(self):
        parent = "model.fit(X,y,eval_set=[(vx,vy)],early_stopping_rounds=50)"
        for callbacks in ["[es]", "(config.es,)", "[callbacks_by_name[key]]", "make_callbacks()", "[partial(custom_callback)]"]:
            with self.subTest(callbacks=callbacks):
                candidate = "model.fit(X,y,eval_set=[(vx,vy)],callbacks=" + callbacks + ")"
                result = inspect_repair_contract(parent, candidate, "type_error")
                self.assertEqual(result["issues"], [])
                self.assertIn("early_stopping", result["uncompared_fields"])

    def test_changed_constructor_does_not_invent_receiver_identity(self):
        parent = "model=XGBRegressor()\nmodel.fit(X,y,eval_set=[(vx,vy)],early_stopping_rounds=50)"
        candidate = "model=ExternalEstimator()\nmodel.fit(X,y)"
        result = inspect_repair_contract(parent, candidate, "type_error")
        self.assertEqual(result["issues"], [])
        self.assertTrue({"early_stopping", "evaluation_data"}.issubset(result["uncompared_fields"]))

    def test_validation_split_and_fold_changes_are_visible(self):
        parent = "a,b = train_test_split(data, test_size=0.2)\ncv=StratifiedKFold(n_splits=5)"
        candidate = "a,b = train_test_split(data, test_size=0.1)\ncv=StratifiedKFold(n_splits=3)"
        result = inspect_repair_contract(parent, candidate, "name_error")
        self.assertEqual(self.fields(result), {"test_size", "folds"})
        result = inspect_repair_contract(parent, "a=data\nb=data\ncv=StratifiedKFold(n_splits=5)", "name_error")
        self.assertIn("validation_split", self.fields(result))

    def test_direct_split_error_can_authorize_only_the_named_split_parameter(self):
        parent = "a,b=train_test_split(data, test_size=0.1)\nlearning_rate=0.05"
        candidate = "a,b=train_test_split(data, test_size=0.3)\nlearning_rate=0.1"
        result = inspect_repair_contract(parent, candidate, "value_error", "The test_size = 72 should be greater or equal to the number of classes = 99")
        self.assertEqual(self.fields(result), {"learning_rate"})

    def test_invalid_or_placeholder_parent_does_not_invent_a_contract(self):
        for parent in ["broken python here", "markdown", ""]:
            result = inspect_repair_contract(parent, "learning_rate=0.1", "name_error")
            self.assertEqual(result["status"], "not_comparable")
            self.assertFalse(result["parent_comparable"])
            self.assertEqual(result["issues"], [])

    def test_repeated_conflicting_values_are_not_a_single_contract(self):
        parent = "learning_rate=0.05\nlearning_rate=0.1"
        result = inspect_repair_contract(parent, "learning_rate=0.2", "name_error")
        self.assertEqual(result["issues"], [])
        self.assertIn("learning_rate", result["uncompared_fields"])

    def test_unknown_library_signatures_are_explicitly_outside_coverage(self):
        parent = "transform=A.Resize(height=IMG_SIZE, width=IMG_SIZE)"
        candidate = "transform=A.Resize(size=(IMG_SIZE, IMG_SIZE))"
        result = inspect_repair_contract(parent, candidate, "value_error")
        self.assertEqual(result["issues"], [])
        self.assertFalse(result["library_api_signatures_checked"])

    def test_feedback_does_not_copy_source_values_or_error_text(self):
        result = inspect_repair_contract(
            "api_key='sk-secret'\nlearning_rate=0.123456789",
            "api_key='sk-secret'\nlearning_rate=0.987654321", "value_error", "private error details",
        )
        rendered = json.dumps(result)
        for secret in ["sk-secret", "0.123456789", "0.987654321", "private error details"]:
            self.assertNotIn(secret, rendered)


if __name__ == "__main__":
    unittest.main()
