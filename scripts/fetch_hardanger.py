"""Download public NVA artifacts, verifying size and recording SHA256 (no credentials)."""
import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLICATION = '01977e2c97f8-09ea4ff5-fd74-48c0-bd99-790e3d8c19ac'
API = 'https://api.nva.unit.no/publication/' + PUBLICATION
DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={
        'Accept': 'application/json', 'User-Agent': 'TFGFormer-reproduction/1.0'}), timeout=60)


def sha256_stream(path, block_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while True:
            block = source.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def open_with_retries(req, attempts=8, timeout=180, direct=False):
    error = None
    for attempt in range(attempts):
        try:
            opener = DIRECT_OPENER if direct else urllib.request
            return opener.open(req, timeout=timeout)
        except Exception as exc:
            error = exc
            if attempt + 1 < attempts:
                time.sleep(min(30, 2 ** attempt))
    raise error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='*')
    parser.add_argument('--all-midfreq', action='store_true',
                        help='download all official monthly 10 Hz MidFreq archives')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--connections', type=int, default=None,
                        help='simultaneous HTTP connections; chunk count remains --workers')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/raw')
    args = parser.parse_args()
    metadata_path = ROOT / 'paper/nva_publication_api.json'
    if not metadata_path.exists():
        with request(API) as response:
            metadata_path.write_bytes(response.read())
    files = {f['name']: f for f in json.loads(metadata_path.read_text())['associatedArtifacts']}
    names = list(args.names)
    if args.all_midfreq:
        names.extend(sorted(name for name in files
                            if name.startswith('MidFreq_') and name.endswith('.zip')))
    names = list(dict.fromkeys(names))
    if not names:
        parser.error('provide artifact names or --all-midfreq')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifests = []
    for number, name in enumerate(names, 1):
        artifact = files[name]
        target = args.output_dir / name
        print(f'[{number}/{len(names)}] {name}', flush=True)
        if not target.exists() or target.stat().st_size != artifact['size']:
            with request(API + '/filelink/' + artifact['identifier']) as response:
                link = json.load(response)['id']
            partial = target.with_suffix(target.suffix + '.part')
            print('Downloading', name, artifact['size'], 'bytes', flush=True)
            if args.workers > 1 and artifact['size'] > 2**20:
                size = artifact['size']
                chunk_size = (size + args.workers - 1) // args.workers
                def download_chunk(index):
                    start = index * chunk_size
                    end = min(size - 1, start + chunk_size - 1)
                    chunk = target.with_suffix(target.suffix + f'.chunk{index}')
                    expected = end - start + 1
                    if chunk.exists() and chunk.stat().st_size == expected:
                        return chunk
                    if chunk.exists() and chunk.stat().st_size > expected:
                        chunk.unlink()
                    error = None
                    for attempt in range(12):
                        offset = chunk.stat().st_size if chunk.exists() else 0
                        if offset == expected:
                            return chunk
                        range_start = start + offset
                        req = urllib.request.Request(
                            link, headers={'Range': f'bytes={range_start}-{end}'})
                        try:
                            with DIRECT_OPENER.open(req, timeout=180) as response:
                                content_range = response.headers.get('Content-Range', '')
                                if (response.status != 206 or
                                        not content_range.startswith(
                                            f'bytes {range_start}-{end}/')):
                                    raise ValueError('Server did not honor byte range')
                                with chunk.open('ab') as out:
                                    shutil.copyfileobj(response, out)
                            if chunk.stat().st_size == expected:
                                return chunk
                            error = ValueError('Chunk length mismatch')
                        except Exception as exc:
                            error = exc
                        if attempt + 1 < 12:
                            time.sleep(min(30, 2 ** attempt))
                    raise error
                connection_count = args.connections or args.workers
                if connection_count < 1:
                    parser.error('--connections must be positive')
                with ThreadPoolExecutor(min(args.workers, connection_count)) as pool:
                    chunks = list(pool.map(download_chunk, range(args.workers)))
                with partial.open('wb') as out:
                    for chunk in chunks:
                        with chunk.open('rb') as source:
                            shutil.copyfileobj(source, out)
            else:
                with open_with_retries(link, direct=True) as response, partial.open('wb') as out:
                    shutil.copyfileobj(response, out)
            if partial.stat().st_size != artifact['size']:
                raise ValueError('Download size mismatch: ' + name)
            partial.rename(target)
            for chunk in target.parent.glob(target.name + '.chunk*'):
                chunk.unlink()
        digest = sha256_stream(target)
        record = {k: artifact[k] for k in ['name', 'identifier', 'size', 'license']}
        record.update(sha256=digest, source=API)
        target.with_suffix(target.suffix + '.provenance.json').write_text(json.dumps(record, indent=2) + '\n')
        manifests.append(record)
        print('Verified', name, digest, flush=True)
    manifest_path = args.output_dir / 'hardanger_midfreq_download_manifest.json'
    manifest_path.write_text(json.dumps({
        'source': API,
        'count': len(manifests),
        'total_bytes': sum(item['size'] for item in manifests),
        'files': manifests,
    }, indent=2) + '\n')
    print('Manifest', manifest_path, flush=True)


if __name__ == '__main__':
    main()
