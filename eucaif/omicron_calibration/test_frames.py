"""Check that a job in SAGE's CPU image can find and read real strain frames (README.md, Section 9.2).

Run by test_frames.sub. It prints, without stopping at the first failure:

1. the frame given by the submit host (gw_data_find on ldas-grid): whether the job sees it and can read 10 s of it;
2. gwdatafind from inside the job, which needs the datafind server and may need a token.

    python test_frames.py <frame path> [--channel L1:DCS-CALIB_STRAIN_C01] [--gps 1256655618]
"""

import argparse
import os
import traceback


def check_read(path: str, channel: str, gps: int) -> None:
    """Print whether ``path`` is visible and 10 s of ``channel`` from ``gps`` can be read from it.

    Parameters
    ----------
    path : str
        Frame file, without ``file://localhost``.
    channel : str
        Strain channel.
    gps : int
        First second to read.
    """
    print(f"frame: {path}")
    print(f"  exists: {os.path.exists(path)}, size: {os.path.getsize(path) if os.path.exists(path) else '-'} B")
    try:
        from gwpy.timeseries import TimeSeries

        data = TimeSeries.read(path, channel, start=gps, end=gps + 10)
        print(f"  read OK: {len(data)} samples at {data.sample_rate}, std {data.value.std():.3e}")
    except Exception:  # noqa: BLE001 (a check: report any failure and go on)
        print("  read FAILED:")
        traceback.print_exc()


def check_datafind(gps: int) -> None:
    """Print what gwdatafind finds from inside the job for L1_HOFT_C01 around ``gps``.

    Parameters
    ----------
    gps : int
        GPS time to look up.
    """
    server = os.environ.get("GWDATAFIND_SERVER") or os.environ.get("LIGO_DATAFIND_SERVER")
    print(f"datafind server in the job: {server}")
    try:
        from gwdatafind import find_urls

        urls = find_urls("L", "L1_HOFT_C01", gps, gps + 10, urltype="file", host=server)
        print(f"  gwdatafind OK: {urls[:2]}")
    except Exception as err:  # noqa: BLE001
        # expected if the job has no server or token: the DAG would then look frames up on the submit host
        print(f"  gwdatafind FAILED: {type(err).__name__}: {err}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frame", help="frame path from gw_data_find on the submit host")
    parser.add_argument("--channel", default="L1:DCS-CALIB_STRAIN_C01")
    parser.add_argument("--gps", type=int, default=1256655618)
    args = parser.parse_args()
    print(f"host: {os.uname().nodename}")
    print(f"/ceph visible: {os.path.isdir('/ceph')}, /archive visible: {os.path.isdir('/archive')}")
    check_read(args.frame.removeprefix("file://localhost"), args.channel, args.gps)
    check_datafind(args.gps)


if __name__ == "__main__":
    main()
