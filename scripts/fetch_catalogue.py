"""Fetch the orbit catalogue for the event into the immutable raw store.

Exists because the catalogued decay dates are the ONLY observational anchor in
this project's causal chain, and they were originally typed into a module as
literals rather than retrieved through the client written to retrieve them.
That left the one observational input as the one input without provenance.

Run this before any analysis that consumes the anchor. The parsed result is
cross-checked against the recorded literals by
events.ground_truth_loader.load_verified_ground_truth, which refuses to return
the anchor if the two disagree.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from thermosphere_consequence.drivers import catalogue as C
from thermosphere_consequence.drivers.raw_store import RawStore
from thermosphere_consequence.drivers.space_weather import http_fetcher


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int-des", default="2022-010", help="COSPAR international designator")
    parser.add_argument("--root", default="data/raw", help="raw store root")
    args = parser.parse_args(argv)

    store = RawStore(args.root)
    fetch = http_fetcher()

    print(f"fetching CelesTrak SATCAT for {args.int_des} ...")
    objects = C.fetch_celestrak_satcat(args.int_des, fetcher=fetch, store=store)
    decayed = C.decayed(objects)
    survivors = C.survivors(objects)
    print(f"  {len(objects)} catalogued: {len(decayed)} decayed, {len(survivors)} on orbit")

    print(f"fetching CelesTrak GP element sets for {args.int_des} ...")
    elements = C.fetch_celestrak_gp(args.int_des, fetcher=fetch, store=store)
    print(f"  {len(elements)} element sets")

    # An observability limit worth surfacing at fetch time rather than in a
    # footnote: element sets exist only for objects that survived long enough
    # to be tracked, which is precisely NOT the objects the decay inversion is
    # fitted to.
    with_elements = {e.norad_id for e in elements}
    lost_with_elements = [o for o in decayed if o.norad_id in with_elements]
    print(
        f"  element sets cover {len(with_elements)} of {len(objects)} objects; "
        f"{len(lost_with_elements)} of the {len(decayed)} decayed objects have one"
    )

    for asset in store.manifest():
        if asset.source == "celestrak" and args.int_des in asset.asset_id:
            print(f"  stored {asset.asset_id}  {asset.byte_count} B  {asset.sha256[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
