import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

BASE = Path('/home/whj/infiniops-validation-20261031')
SOURCE = BASE / 'unified-source-r9/InfiniOps-next'
EVIDENCE = BASE / 'sdk-extension-r17'
ARCHIVE_HASH = 'b75f4d9896168c5396f0c1a7ad3152d08c792daf4c08581cd064c227310657f9'
RT = BASE / 'linux-unified-r6/rt-prefix'
CMAKE = '/usr/local/bin/cmake'
NINJA = '/usr/local/bin/ninja'
COMPILER = '/usr/bin/g++'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, document):
    with path.open('x') as output:
        json.dump(document, output, indent=2, sort_keys=True)
        output.write('\n')


def main():
    EVIDENCE.mkdir(exist_ok=False)
    overlay_path = BASE / 'overlay-r17-unified-source-r9.json'
    overlay = json.loads(overlay_path.read_text())
    if overlay['archive_sha256'] != ARCHIVE_HASH:
        raise RuntimeError('wrong source overlay identity')
    if sha(BASE / 'unified-source-r17.tar.gz') != ARCHIVE_HASH:
        raise RuntimeError('source archive bytes mismatch')
    shutil.copy2(overlay_path, EVIDENCE / 'source-overlay.json')
    shutil.copy2(__file__, EVIDENCE / 'driver.py')
    tracked = overlay['files']

    def source_hashes():
        result = {name: sha(SOURCE / name) for name in tracked}
        if result != tracked:
            changed = [name for name in tracked if tracked[name] != result[name]]
            raise RuntimeError('source differs from r17 overlay: ' + repr(changed))
        return result

    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['OMP_NUM_THREADS'] = '2'
    env['CMAKE_BUILD_PARALLEL_LEVEL'] = '2'
    env['LD_LIBRARY_PATH'] = str(RT / 'lib')
    for key in ('LD_PRELOAD', 'CMAKE_PREFIX_PATH', 'CPATH', 'CPLUS_INCLUDE_PATH',
                'LIBRARY_PATH', 'CMAKE_TOOLCHAIN_FILE', 'CXXFLAGS', 'CPPFLAGS',
                'LDFLAGS', 'PYTHONPATH'):
        env.pop(key, None)
    report = {
        'source_archive_sha256': ARCHIVE_HASH,
        'remote_source': str(SOURCE),
        'remote_evidence': str(EVIDENCE),
        'sdk_qualified': False,
        'scope': 'CPU SDK extension/install and actual migration incremental guards; not GPU or performance qualification',
        'commands': [],
        'verified_source_files': len(tracked),
        'source_sha256_before': source_hashes(),
    }
    write_new(EVIDENCE / 'inputs.json', report)

    def run(label, command, cwd=SOURCE, rejection=None):
        command = [str(value) for value in command]
        logfile = EVIDENCE / (label + '.log')
        started = time.monotonic()
        with logfile.open('x') as output:
            process = subprocess.run(command, cwd=cwd, env=env,
                                     stdout=output, stderr=subprocess.STDOUT,
                                     timeout=1800)
        text = logfile.read_text(errors='replace')
        accepted = ((process.returncode == 0) if rejection is None
                    else process.returncode != 0 and rejection in text)
        row = {'label': label, 'command': command, 'cwd': str(cwd),
               'exit_code': process.returncode, 'expected_rejection': rejection,
               'expected_result_observed': accepted,
               'elapsed_seconds': time.monotonic() - started,
               'log': logfile.name, 'log_sha256': sha(logfile)}
        report['commands'].append(row)
        write_new(EVIDENCE / (label + '.json'), row)
        print(label, 'PASS' if accepted else 'FAIL', process.returncode, flush=True)
        if not accepted:
            raise RuntimeError('unexpected command outcome: ' + label + '\n' + text[-7000:])
        return row

    def fingerprints(directory):
        return {p.relative_to(directory).as_posix(): sha(p)
                for p in sorted(directory.rglob('*')) if p.is_file()}

    try:
        run('compiler-version', [COMPILER, '--version'])
        run('cmake-version', [CMAKE, '--version'])
        run('sdk-driver', [sys.executable, '-B', SOURCE / 'tools/verify_sdk.py',
                          '--cmake', CMAKE, '--ninja', NINJA, '--compiler', COMPILER,
                          '--rt-prefix', RT,
                          '--rt-source', BASE / 'unified-source-r6/verification/.cache/sources/InfiniRT',
                          '--rt-source-manifest', BASE / 'unified-source-r6/verification/baseline/stack.lock.json',
                          '--work', EVIDENCE / 'work', '--report', EVIDENCE / 'report.json'])
        sdk = json.loads((EVIDENCE / 'report.json').read_text())
        if sdk['status'] != 'passed' or len(sdk['commands']) != 40:
            raise RuntimeError('SDK chain did not complete exactly 40 commands')
        for command in sdk['commands']:
            path = EVIDENCE / 'work' / command['log']
            if command['exit_code'] or sha(path) != command['log_sha256']:
                raise RuntimeError('SDK command evidence mismatch')
            shutil.copy2(path, EVIDENCE / path.name)
        report['sdk_command_count'] = len(sdk['commands'])
        run('root-python-tests', [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'])

        # Mutations occur exclusively in a disposable source copy, with a
        # distinct already-built LM-compatibility CPU build directory.
        guard_source = EVIDENCE / 'guard-source'
        guard_build = EVIDENCE / 'guard-build'
        guard_source.mkdir()
        for folder in ('cmake', 'compatibility', 'contracts', 'defaults', 'include',
                       'providers', 'src', 'tests', 'tools'):
            path = SOURCE / folder
            if path.exists():
                shutil.copytree(path, guard_source / folder,
                                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for name in ('CMakeLists.txt', 'LICENSE', 'THIRD_PARTY.txt'):
            shutil.copy2(SOURCE / name, guard_source / name)
        (guard_source / 'verification/baseline').mkdir(parents=True)
        for name in ('stack.lock.json', 'lm-inventory.json'):
            shutil.copy2(SOURCE / 'verification/baseline' / name,
                         guard_source / 'verification/baseline' / name)
        before_guard = fingerprints(guard_source)
        configure = [CMAKE, '-S', guard_source, '-B', guard_build, '-G', 'Ninja',
                     '-DCMAKE_MAKE_PROGRAM=' + NINJA,
                     '-DCMAKE_CXX_COMPILER=' + COMPILER,
                     '-DPython3_EXECUTABLE=' + sys.executable,
                     '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_INSTALL_LIBDIR=lib',
                     '-DCMAKE_PREFIX_PATH=' + str(RT),
                     '-DINFINIOPS_ENABLE_LM_COMPAT=ON',
                     '-DINFINIOPS_ENABLE_NVIDIA=OFF', '-DBUILD_TESTING=OFF']
        build = [CMAKE, '--build', guard_build, '--parallel', '2']
        run('guards-baseline-configure', configure)
        run('guards-baseline-build', build)
        library = guard_build / 'libinfiniops.so'
        original_library = sha(library)
        guards = []

        def guard(label, relative, mutation, reason):
            path = guard_source / relative
            original = path.read_bytes() if path.exists() else None
            old_times = ((path.stat().st_atime_ns, path.stat().st_mtime_ns)
                         if original is not None else None)
            try:
                mutation(path)
                row = run('guard-' + label, build, rejection=reason)
                unchanged = sha(library) == original_library
                if not unchanged:
                    raise RuntimeError('rejected incremental build replaced old library')
                row['previous_library_preserved'] = unchanged
                guards.append(row)
            finally:
                if original is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(original)
                    os.utime(path, ns=old_times)
            run('restore-' + label + '-configure', configure)
            run('restore-' + label + '-build', build)
            if sha(library) != original_library:
                raise RuntimeError('restored identical inputs changed prior library')

        def append(path):
            path.write_bytes(path.read_bytes() + b'\n// negative guard mutation\n')

        guard('kernel-changed', 'providers/lm_native/src/native/cpu/ops/add/add.h',
              append, 'Native input differs from the fixed source')
        guard('public-changed', 'compatibility/infiniops-1ca4777/src/base/add.h',
              append, 'Public declaration differs from the fixed source')

        def omit_provider(path):
            manifest = json.loads(path.read_text())
            count = len(manifest['providers'])
            manifest['providers'] = [p for p in manifest['providers']
                                     if not (p['operator'] == 'add' and p['device'] == 'cpu')]
            if len(manifest['providers']) != count - 1:
                raise RuntimeError('provider omission fixture did not remove one entry')
            path.write_text(json.dumps(manifest))

        guard('provider-omitted', 'providers/lm_native/source-manifest.json',
              omit_provider, 'Native provider inventory differs from the fixed profile/source')
        guard('provider-source-deleted', 'providers/lm_native/src/native/cpu/ops/add/add.h',
              lambda p: p.unlink(), 'Missing migration input: src/native/cpu/ops/add/add.h')
        guard('old-dispatcher-added', 'providers/lm_native/src/operator.h',
              lambda p: p.write_bytes(b'// forbidden old dispatcher sentinel\n'),
              'Unexpected or missing imported native source')
        if fingerprints(guard_source) != before_guard:
            raise RuntimeError('guard source was not fully restored')
        report['migration_guards'] = guards
        report['guard_library_sha256'] = original_library
        report['guard_source_restored'] = True
        report['source_sha256_after'] = source_hashes()
        report['source_unchanged'] = report['source_sha256_before'] == report['source_sha256_after']
        report['status'] = 'passed'
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = str(error)
        (EVIDENCE / 'failure.log').write_text(traceback.format_exc())
        raise
    finally:
        write_new(EVIDENCE / 'provenance.json', report)
        # Include every command log/report, never huge build trees. Retain all
        # failures under their original label, including after later restores.
        manifest = {p.name: sha(p) for p in EVIDENCE.iterdir() if p.is_file()}
        write_new(EVIDENCE / 'SHA256.json', manifest)


if __name__ == '__main__':
    main()
