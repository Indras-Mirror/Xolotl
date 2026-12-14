import os, subprocess, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import cache_drop, replicas, server, split


class CacheDrop(unittest.TestCase):
    def test_default_off(self):
        self.assertFalse(cache_drop.enabled({}))
        self.assertFalse(cache_drop.enabled({"STRATA_DROP_CACHE_ON_EXIT": "0"}))
        self.assertFalse(cache_drop.enabled({"STRATA_DROP_CACHE_ON_EXIT": None}))

    @unittest.skipIf(os.name == "nt", "POSIX only")
    def test_on(self):
        self.assertTrue(cache_drop.enabled({"STRATA_DROP_CACHE_ON_EXIT": "1"}))

    def test_files_and_advise(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.gguf").write_bytes(b"x")
            os.mkdir(os.path.join(d, "sub"))
            Path(d, "sub", "b.bin").write_bytes(b"y")
            self.assertEqual(len(cache_drop.model_files([d, "/no/such", None])), 2)
            seen = []
            self.assertEqual(cache_drop.drop([d], advise=lambda fd, o, n, how: seen.append(how)), 2)
            self.assertEqual(len(seen), 2)

    def test_not_while_engine_runs_or_not_opted_in(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"STRATA_DROP_CACHE_ON_EXIT": "1"}
            calls = []
            run = lambda *a: calls.append(1)
            alive = SimpleNamespace(proc=SimpleNamespace(poll=lambda: None), spawn=("e", ["--native", d]), model_path=d)
            self.assertEqual(cache_drop.drop_after_exit(alive, env, run), 0)
            gone = SimpleNamespace(proc=SimpleNamespace(poll=lambda: 0), spawn=("e", ["--native", d]), model_path=d)
            self.assertEqual(cache_drop.drop_after_exit(gone, {}, run), 0)
            self.assertEqual(calls, [])

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_model_files_deduplicates_paths_symlinks_and_survives_broken_link(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = root / "a.gguf"
            b = root / "b.gguf"
            a.write_bytes(b"a")
            b.write_bytes(b"b")
            link = root / "alias.gguf"
            link.symlink_to(a)
            broken = root / "broken.gguf"
            broken.symlink_to(root / "missing.gguf")
            pack_real = root / "pack_real"
            pack_real.mkdir()
            c = pack_real / "experts.bin"
            c.write_bytes(b"c")
            pack_link = root / "pack_link"
            pack_link.symlink_to(pack_real)

            files = cache_drop.model_files([str(pack_link), str(a), str(link), str(broken)])
            self.assertEqual(len(files), 2)
            inodes = {os.stat(f).st_ino for f in files}
            self.assertEqual(inodes, {a.stat().st_ino, c.stat().st_ino})

            all_files = cache_drop.model_files([str(root), str(a), str(link), str(pack_link), str(broken)])
            self.assertEqual(len(all_files), 3)
            self.assertEqual({os.stat(f).st_ino for f in all_files}, {a.stat().st_ino, b.stat().st_ino, c.stat().st_ino})

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_model_files_expands_split_gguf_shards_including_hf_symlinks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            blobs = root / "blobs"
            snap = root / "snapshots" / "rev1"
            blobs.mkdir(parents=True)
            snap.mkdir(parents=True)
            blob1 = blobs / "sha1"
            blob2 = blobs / "sha2"
            blob3 = blobs / "sha3"
            blob1.write_bytes(b"1")
            blob2.write_bytes(b"2")
            blob3.write_bytes(b"3")
            s1 = snap / "qwen-00001-of-00003.gguf"
            s2 = snap / "qwen-00002-of-00003.gguf"
            s3 = snap / "qwen-00003-of-00003.gguf"
            s1.symlink_to(blob1)
            s2.symlink_to(blob2)
            s3.symlink_to(blob3)

            # Passing shard 1 alone expands to all 3 shards via snapshot naming,
            # and passing shard 2 as well does not double-count.
            files = cache_drop.model_files([str(s1), str(s2)])
            self.assertEqual(len(files), 3)
            self.assertEqual({os.stat(f).st_ino for f in files}, {blob1.stat().st_ino, blob2.stat().st_ino, blob3.stat().st_ino})

            # Missing sibling is skipped gracefully.
            s3.unlink()
            files_partial = cache_drop.model_files([str(s1)])
            self.assertEqual(len(files_partial), 2)

            # Out-of-bounds or invalid shard numbers do not loop or fail.
            bad = root / "weird-00001-of-99999.gguf"
            bad.write_bytes(b"x")
            self.assertEqual(cache_drop.model_files([str(bad)]), [str(bad)])

    @unittest.skipIf(os.name == "nt", "POSIX only")
    def test_drop_after_exit_flags_equals_extra_weights_cwd_and_vision(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rel_pack = root / "pack"
            rel_pack.mkdir()
            (rel_pack / "experts.bin").write_bytes(b"e")
            s1 = root / "m-00001-of-00002.gguf"
            s2 = root / "m-00002-of-00002.gguf"
            s1.write_bytes(b"1")
            s2.write_bytes(b"2")
            ple = root / "ple.gguf"
            ple.write_bytes(b"p")
            draft = root / "draft.gguf"
            draft.write_bytes(b"d")
            lora = root / "lora.gguf"
            lora.write_bytes(b"l")
            mmproj = root / "mmproj.gguf"
            mmproj.write_bytes(b"v")

            args = [
                "--native", "--pack=pack",                    # dangling --native must not eat --pack=pack
                f"--model={s1}",
                "--ple-gguf", str(ple),
                "--draft-model", str(draft),
                "--lora-scaled", str(lora), "0.5",
            ]
            engine = SimpleNamespace(proc=None, spawn=("strata", args, str(root), None, None, False, None))
            vision = SimpleNamespace(
                proc=None,
                spawn=(["strata-vision", "--mmproj", str(mmproj), "--model", str(s1)], str(root / "vision.log"), {}),
            )

            advised = []
            n = cache_drop.drop_after_exit(
                engine,
                env={"STRATA_DROP_CACHE_ON_EXIT": "1"},
                advise=lambda fd, o, l, how: advised.append(os.fstat(fd).st_ino),
                extra=(vision,),
            )
            expected = {
                (rel_pack / "experts.bin").stat().st_ino,
                s1.stat().st_ino,
                s2.stat().st_ino,
                ple.stat().st_ino,
                draft.stat().st_ino,
                lora.stat().st_ino,
                mmproj.stat().st_ino,
            }
            self.assertEqual(n, len(expected))
            self.assertEqual(len(advised), len(expected))
            self.assertEqual(set(advised), expected)

            # Malformed spawn tuples must not raise and fall back to model_path resolved via cwd.
            for bad_spawn in (None, (), ("strata",), ("strata", None), ("strata", str(root / "engine.log"))):
                with self.subTest(bad_spawn=bad_spawn):
                    e_bad = SimpleNamespace(proc=None, spawn=bad_spawn, model_path=str(ple))
                    seen = []
                    self.assertEqual(
                        cache_drop.drop_after_exit(e_bad, {"STRATA_DROP_CACHE_ON_EXIT": "1"}, lambda *a: seen.append(1)),
                        1,
                    )
                    self.assertEqual(len(seen), 1)

            # Relative model_path fallback resolves against spawn[2] cwd.
            e_rel = SimpleNamespace(proc=None, spawn=("strata", ["--batch", "2"], str(root)), model_path="pack")
            seen_rel = []
            self.assertEqual(
                cache_drop.drop_after_exit(e_rel, {"STRATA_DROP_CACHE_ON_EXIT": "1"}, lambda *a: seen_rel.append(1)),
                1,
            )

    @unittest.skipIf(os.name == "nt", "POSIX only")
    def test_drop_after_exit_composite_replica_and_split_engines(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "model.gguf"
            arena = root / "arena.bin"
            mmproj = root / "mmproj.gguf"
            model.write_bytes(b"m")
            arena.write_bytes(b"a")
            mmproj.write_bytes(b"v")
            env = {"STRATA_DROP_CACHE_ON_EXIT": "1"}

            # ReplicaEngine: refuses while ANY replica still runs; deduplicates once all exit.
            r0 = SimpleNamespace(proc=SimpleNamespace(poll=lambda: 0), spawn=("e", ["--native", str(model)]))
            r1 = SimpleNamespace(proc=SimpleNamespace(poll=lambda: None), spawn=("e", ["--native", str(model)]))
            rep = replicas.ReplicaEngine([r0, r1])
            calls = []
            self.assertEqual(cache_drop.drop_after_exit(rep, env, lambda *a: calls.append(1)), 0)
            self.assertEqual(calls, [])

            r1.proc = SimpleNamespace(poll=lambda: 0)
            advised = []
            self.assertEqual(
                cache_drop.drop_after_exit(rep, env, lambda fd, *_: advised.append(os.fstat(fd).st_ino)),
                1,
            )
            self.assertEqual(advised, [model.stat().st_ino])

            # SplitEngine: refuses while prefill still runs even if decode has exited.
            prefill = SimpleNamespace(
                proc=SimpleNamespace(poll=lambda: None),
                spawn=("e", ["--native", str(model), "--shared-expert-arena", str(arena)]),
            )
            decode = SimpleNamespace(
                proc=SimpleNamespace(poll=lambda: 0),
                spawn=("e", ["--native", str(model), "--shared-expert-arena", str(arena)]),
            )
            sp = split.SplitEngine(prefill, decode, work_dir=str(root / "split-work"))
            calls = []
            self.assertEqual(cache_drop.drop_after_exit(sp, env, lambda *a: calls.append(1)), 0)
            self.assertEqual(calls, [])

            # Also refuses when an extra sidecar (vision) is still running.
            prefill.proc = None
            live_vision = SimpleNamespace(
                proc=SimpleNamespace(poll=lambda: None),
                spawn=(["strata-vision", "--mmproj", str(mmproj), "--model", str(model)], None, {}),
            )
            self.assertEqual(cache_drop.drop_after_exit(sp, env, lambda *a: calls.append(1), extra=(live_vision,)), 0)
            self.assertEqual(calls, [])

            # Once prefill, decode, and vision have all exited, advises model + arena + mmproj once each.
            live_vision.proc = None
            advised = []
            self.assertEqual(
                cache_drop.drop_after_exit(sp, env, lambda fd, *_: advised.append(os.fstat(fd).st_ino), extra=(live_vision,)),
                3,
            )
            self.assertEqual(set(advised), {model.stat().st_ino, arena.stat().st_ino, mmproj.stat().st_ino})

            # Plain Mock does not recurse infinitely via __getattr__.
            self.assertEqual(cache_drop.drop_after_exit(mock.Mock(), env, lambda *a: None), 0)

    @unittest.skipIf(os.name == "nt", "POSIX only")
    def test_server_shutdown_drops_cache_on_normal_exit_and_double_ctrl_c(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            s1 = root / "m-00001-of-00002.gguf"
            s2 = root / "m-00002-of-00002.gguf"
            mmproj = root / "mmproj.gguf"
            s1.write_bytes(b"1")
            s2.write_bytes(b"2")
            mmproj.write_bytes(b"v")
            env = {"STRATA_DROP_CACHE_ON_EXIT": "1"}

            # 1. Normal clean shutdown (no KeyboardInterrupt) MUST drop cache once closers finish.
            engine = SimpleNamespace(proc=SimpleNamespace(poll=lambda: None), spawn=("strata", ["--native", str(s1)]))
            vision = SimpleNamespace(
                proc=SimpleNamespace(poll=lambda: None),
                spawn=(["strata-vision", "--mmproj", str(mmproj), "--model", str(s1)], None, {}),
            )
            closed = []

            def close_engine():
                closed.append("engine")
                engine.proc = None

            def close_vision():
                closed.append("vision")
                vision.proc = None

            advised = []
            server._run_shutdown_closers(
                [lambda: closed.append("httpd"), close_engine, close_vision],
                engine,
                vision,
                env=env,
                advise=lambda fd, *_: advised.append(os.fstat(fd).st_ino),
            )
            self.assertEqual(closed, ["httpd", "engine", "vision"])
            self.assertEqual(set(advised), {s1.stat().st_ino, s2.stat().st_ino, mmproj.stat().st_ino})
            self.assertEqual(len(advised), 3)

            # Opt-out default: advise is never called on normal shutdown.
            advised_off = []
            server._run_shutdown_closers([lambda: None], engine, vision, env={}, advise=lambda *a: advised_off.append(1))
            self.assertEqual(advised_off, [])

            # 2. Double Ctrl+C during SplitEngine.close(): kills & waits on BOTH real child processes before dropping.
            p_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            d_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            self.addCleanup(lambda: (p_proc.kill(), p_proc.wait()) if p_proc.poll() is None else None)
            self.addCleanup(lambda: (d_proc.kill(), d_proc.wait()) if d_proc.poll() is None else None)

            prefill = SimpleNamespace(proc=p_proc, spawn=("strata", ["--native", str(s1)]))
            decode = SimpleNamespace(proc=d_proc, spawn=("strata", ["--native", str(s1)]))
            sp = split.SplitEngine(prefill, decode, work_dir=str(root / "split-work"))

            def interrupted_close():
                raise KeyboardInterrupt

            advised_ki = []
            server._run_shutdown_closers(
                [interrupted_close],
                sp,
                None,
                env=env,
                advise=lambda fd, *_: advised_ki.append(os.fstat(fd).st_ino),
            )
            self.assertIsNotNone(p_proc.poll())
            self.assertIsNotNone(d_proc.poll())
            self.assertEqual(set(advised_ki), {s1.stat().st_ino, s2.stat().st_ino})

            # 3. If a killed process stays stuck (poll() remains None after wait times out), do NOT advise.
            stuck_proc = SimpleNamespace(
                poll=lambda: None,
                kill=lambda: None,
                wait=lambda timeout=None: (_ for _ in ()).throw(subprocess.TimeoutExpired("strata", timeout or 0)),
            )
            stuck_engine = SimpleNamespace(proc=stuck_proc, spawn=("strata", ["--native", str(s1)]))
            advised_stuck = []
            server._run_shutdown_closers(
                [interrupted_close],
                stuck_engine,
                None,
                env=env,
                advise=lambda *a: advised_stuck.append(1),
            )
            self.assertEqual(advised_stuck, [])

            # 4. If engine.close() raises EngineStuck while proc is still alive, exception propagates without advising.
            def raise_stuck():
                raise server.EngineStuck("still releasing")

            advised_err = []
            with self.assertRaises(server.EngineStuck):
                server._run_shutdown_closers(
                    [raise_stuck],
                    stuck_engine,
                    None,
                    env=env,
                    advise=lambda *a: advised_err.append(1),
                )
            self.assertEqual(advised_err, [])


if __name__ == "__main__":
    unittest.main()
