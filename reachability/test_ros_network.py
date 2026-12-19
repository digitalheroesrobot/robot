"""ROS network configuration and isolation (no ROS installation required)."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


network = load_module("ros_network", ROOT / "scripts" / "ros_network.py")
scope = load_module("ros_process_scope", ROOT / "controlstation" /
                    "control_station" / "ros_process_scope.py")


class ROSNetworkTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.config = self.root / ".openarmx_ros_network.json"
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.script = scripts / "ros_network.py"
        shutil.copyfile(ROOT / "scripts" / "ros_network.py", self.script)

    def cli(self, *args, **kwargs):
        return subprocess.run([sys.executable, str(self.script), *args],
                              capture_output=True, text=True, **kwargs)

    def test_defaults_are_distinct_and_no_file_is_written(self):
        self.assertEqual(network.read_config(self.config), {"painting": 25, "control": 26})
        self.assertFalse(self.config.exists())

    def test_updates_are_persistent_and_partial(self):
        self.assertEqual(self.cli("set", "--painting", "40", "--control", "41").returncode, 0)
        self.assertEqual(self.cli("set", "--control", "42").returncode, 0)
        self.assertEqual(network.read_config(self.config), {"painting": 40, "control": 42})
        self.assertEqual(self.cli("get", "painting").stdout.strip(), "40")
        self.assertEqual(self.cli("get", "control").stdout.strip(), "42")

    def test_invalid_values_leave_existing_config_unchanged(self):
        self.cli("set", "--painting", "40", "--control", "41")
        before = self.config.read_bytes()
        for args in (("--painting", "41"), ("--control", "102"),
                     ("--painting", "-1"), ("--painting", "2.5")):
            with self.subTest(args=args):
                self.assertNotEqual(self.cli("set", *args).returncode, 0)
                self.assertEqual(self.config.read_bytes(), before)

    def test_pair_can_be_swapped_atomically(self):
        self.assertEqual(self.cli("set", "--painting", "26", "--control", "25").returncode, 0)
        self.assertEqual(network.read_config(self.config), {"painting": 26, "control": 25})

    def test_malformed_configuration_fails_closed(self):
        for payload in ("{bad", '{"painting": 2}', '{"painting": true, "control": 7}',
                        '{"painting": 3, "control": 3}', '{"painting": 3.0, "control": 4}'):
            self.config.write_text(payload)
            with self.subTest(payload=payload):
                self.assertNotEqual(self.cli("get", "painting").returncode, 0)
                env = {"ROS_DOMAIN_ID": "99"}
                with self.assertRaises(ValueError):
                    network.configure_application("painting", self.config, env)
                self.assertEqual(env, {"ROS_DOMAIN_ID": "99"})

    def test_app_startup_overrides_inherited_id_and_preserves_other_env(self):
        network.write_config({"painting": 56, "control": 57}, self.config)
        for app, expected in (("painting", "56"), ("control", "57")):
            env = {"ROS_DOMAIN_ID": "99", "ROS_LOCALHOST_ONLY": "1"}
            self.assertEqual(network.configure_application(app, self.config, env), int(expected))
            self.assertEqual(env["ROS_DOMAIN_ID"], expected)
            self.assertEqual(env["ROS_LOCALHOST_ONLY"], "1")
            self.assertTrue(env["OPENARMX_ROS_OWNER"].endswith(":" + app))

    def test_manual_exec_propagates_domain_and_does_not_mark_as_owned(self):
        self.cli("set", "--painting", "40", "--control", "41")
        for app, expected in (("painting", "40"), ("control", "41")):
            env = dict(os.environ, ROS_DOMAIN_ID="99", OPENARMX_ROS_OWNER="foreign",
                       ROS_LOCALHOST_ONLY="1")
            result = self.cli("exec", app, "--", sys.executable, "-c",
                              "import os,json; print(json.dumps([os.getenv('ROS_DOMAIN_ID'),"
                              "os.getenv('ROS_LOCALHOST_ONLY'),os.getenv('OPENARMX_ROS_OWNER')]))",
                              env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), [expected, "1", None])

    def test_manual_exec_propagates_exit_code(self):
        result = self.cli("exec", "control", "--", sys.executable, "-c", "raise SystemExit(17)")
        self.assertEqual(result.returncode, 17)

    def test_scope_rejects_other_domain_and_other_application(self):
        with patch.dict(os.environ, {"ROS_DOMAIN_ID": "26", "OPENARMX_ROS_OWNER": "/ws:control"}):
            own = {b"ROS_DOMAIN_ID": b"26", b"OPENARMX_ROS_OWNER": b"/ws:control"}
            self.assertTrue(scope.owned_environment(own))
            for env in (None, {}, {b"ROS_DOMAIN_ID": b"26"},
                        {**own, b"ROS_DOMAIN_ID": b"25"},
                        {**own, b"OPENARMX_ROS_OWNER": b"/ws:painting"},
                        {**own, b"OPENARMX_ROS_OWNER": b"/other:control"}):
                self.assertFalse(scope.owned_environment(env))
            self.assertTrue(scope.in_current_domain({b"ROS_DOMAIN_ID": b"26"}))
            self.assertFalse(scope.in_current_domain({b"ROS_DOMAIN_ID": b"25"}))

    def test_process_environment_fails_closed_for_missing_process(self):
        self.assertIsNone(scope.process_environment(123, self.root))
        proc = self.root / "123"
        proc.mkdir()
        (proc / "environ").write_bytes(b"ROS_DOMAIN_ID=26\0OPENARMX_ROS_OWNER=/ws:control\0")
        self.assertEqual(scope.process_environment(123, self.root)[b"ROS_DOMAIN_ID"], b"26")

    def test_domains_reach_real_child_processes(self):
        for app, expected in (("painting", "25"), ("control", "26")):
            env = dict(os.environ)
            network.configure_application(app, self.config, env)
            result = subprocess.run(["bash", "-c", "printf '%s' \"$ROS_DOMAIN_ID\""],
                                    env=env, text=True, capture_output=True, check=True)
            self.assertEqual(result.stdout, expected)

    def test_real_process_scope_distinguishes_application_children(self):
        processes = []
        try:
            for app in ("painting", "control"):
                env = dict(os.environ)
                network.configure_application(app, self.config, env)
                process = subprocess.Popen([sys.executable, "-c",
                                            "import time; time.sleep(30)"], env=env)
                processes.append(process)
            env = dict(os.environ)
            network.configure_application("control", self.config, env)
            with patch.dict(os.environ, env):
                self.assertFalse(scope.owns_process(processes[0].pid))
                self.assertTrue(scope.owns_process(processes[1].pid))
        finally:
            for process in processes:
                process.terminate()
                process.wait(timeout=5)

    def test_shutdown_does_not_signal_other_app_or_unowned_processes(self):
        # Load shutdown with a stub common module: no Qt or ROS is required.
        package = types.ModuleType("network_test_control")
        package.__path__ = []
        common = types.ModuleType("network_test_control.common")
        common._current_process_ancestors = lambda: set()
        common._is_ros_or_rviz_process = lambda *_: True
        with patch.dict(sys.modules, {
            "network_test_control": package,
            "network_test_control.common": common,
            "network_test_control.ros_process_scope": scope,
        }):
            shutdown = load_module("network_test_control.shutdown",
                                   ROOT / "controlstation" / "control_station" / "shutdown.py")
        processes = [{"pid": pid, "category": "ros"} for pid in (111, 222, 333)]
        alive = {111, 222, 333}

        def signal_fake(pid, sig):
            alive.discard(pid)

        with patch.object(shutdown, "_process_snapshot", return_value=(processes, [])), \
             patch.object(shutdown, "owns_process", side_effect=lambda pid: pid == 111), \
             patch.object(shutdown, "_alive", side_effect=lambda pid: pid in alive), \
             patch.object(shutdown.os, "kill", side_effect=signal_fake) as signal_call:
            ok, targets, remaining = shutdown.stop_process_category("ros")
        self.assertTrue(ok)
        self.assertEqual([p["pid"] for p in targets], [111])
        self.assertEqual(remaining, [])
        self.assertEqual(alive, {222, 333})
        self.assertTrue(all(call.args[0] == 111 for call in signal_call.call_args_list))


if __name__ == "__main__":
    unittest.main()
