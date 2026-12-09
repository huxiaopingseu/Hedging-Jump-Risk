#!/usr/bin/env python3
"""Verify references against Crossref and print canonical metadata."""
import json
import time
import urllib.parse
import urllib.request

REFS = [
    # (key, query)  — DOI if known, else title search string
    ("schweizer1991", "10.1016/0304-4149(91)90053-D"),
    ("schweizer1995", "10.1080/07362999508809418"),
    ("barndorff1998", "10.1007/s007800050032"),
    ("barndorff1997", "10.1111/1467-9469.00045"),
    ("fang2008", "10.1137/080718061"),
    ("fang2009", "10.1007/s00211-009-0252-4"),
    ("chan1999", "10.1214/aoap/1029962753"),
    ("frittelli2000", "10.1111/1467-9965.00079"),
    ("longstaff2001", "10.1093/rfs/14.1.113"),
    ("barone1987", "10.1111/j.1540-6261.1987.tb02569.x"),
    ("diebold1995", "10.1080/07350015.1995.10524599"),
    ("carrwu2003", "10.1111/1540-6261.00544"),
    ("carrgeman2002", "10.1086/338705"),
    ("eberlein1995", "10.3150/bj/1171301922"),
    ("pan2002", "10.1016/S0304-405X(01)00088-5"),
    ("eraker2004", "10.1111/j.1540-6261.2004.00666.x"),
    ("bakshi1997", "10.1111/j.1540-6261.1997.tb02749.x"),
    ("contvolt2005", "10.1137/S0036142903436186"),
    ("arai2005", "10.1007/s00780-004-0134-7"),
    ("vandaele2008", "10.1016/j.insmatheco.2008.01.001"),
    ("dhalluin2005", "10.1093/imanum/drh011"),
    ("fujiwara2003", "10.1007/s007800200097"),
    ("ait2012", "10.1257/jel.50.4.1007"),
    ("duffie2000", "10.1111/1468-0262.00164"),
    ("merton1976", "10.1016/0304-405X(76)90022-2"),
    ("kou2002", "10.1287/mnsc.48.8.1086.166"),
    ("tankov2011", "10.1007/978-3-642-14660-2_3"),
]

HEADERS = {"User-Agent": "ref-check/1.0 (mailto:hxpnj@seu.edu.cn)"}


def fetch(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def main():
    for key, q in REFS:
        try:
            if q.startswith("10."):
                url = "https://api.crossref.org/works/" + urllib.parse.quote(q)
                msg = fetch(url)["message"]
            else:
                url = "https://api.crossref.org/works?query.bibliographic=" + urllib.parse.quote(q) + "&rows=1"
                msg = fetch(url)["message"]["items"][0]
            title = (msg.get("title") or [""])[0][:80]
            year = (msg.get("issued", {}).get("date-parts", [[None]])[0][0])
            venue = (msg.get("container-title") or [""])[0][:50]
            vol = msg.get("volume", "")
            page = msg.get("page", "")
            doi = msg.get("DOI", "")
            print(f"[OK ] {key:16s} {year}  {title}")
            print(f"          {venue}  vol={vol} pp={page}  DOI={doi}")
        except Exception as e:
            print(f"[ERR] {key:16s} {type(e).__name__}: {e}")
        time.sleep(0.4)


if __name__ == "__main__":
    main()
