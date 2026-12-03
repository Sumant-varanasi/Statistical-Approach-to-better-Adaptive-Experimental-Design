"""
Download the public data files the validation scripts use, into validation/data/ (not in git).

    python validation/fetch_data.py

Nothing else is sent anywhere: four plain downloads from the repositories of the authors.  Each file
keeps the terms of its source; the first two may not be redistributed, which is why none of the data
is stored in this repository.  If you use them, cite the papers below.
"""
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = [
    dict(to="ocm_nguyen/ocm_hte.csv",
         url="https://cads.eng.hokudai.ac.jp/private-media/ce5f5ab3-86a2-4ee1-a386-bf41092a973c/21010bbe-0a5c-4d12-a5fa-84eea540e4be_4AczRL3.csv",
         page="https://cads.eng.hokudai.ac.jp/datamanagement/datasources/21010bbe-0a5c-4d12-a5fa-84eea540e4be/",
         cite="T. N. Nguyen et al., ACS Catal. 2020, 10, 921-932, doi 10.1021/acscatal.9b04293",
         terms="free download; the paper must be cited; not for redistribution", used_by="ocm_replay.py"),
    dict(to="ocm_ohyama/ocm_namnw.csv",
         url="https://cads.eng.hokudai.ac.jp/private-media/ce5f5ab3-86a2-4ee1-a386-bf41092a973c/b0a47d7f-d136-4116-bc58-a9e9d65e3e47.csv",
         page="https://cads.eng.hokudai.ac.jp/datamanagement/datasources/b0a47d7f-d136-4116-bc58-a9e9d65e3e47/",
         cite="J. Ohyama, S. Nishimura, K. Takahashi, ChemCatChem 2019, 11, 4307-4313, doi 10.1002/cctc.201900843",
         terms="free download; the paper must be cited; not for redistribution", used_by="(kept for a later check)"),
    dict(to="methanol_slotboom/Data_Methanol_Kinetics.csv",
         url="https://data.mendeley.com/public-files/datasets/fxwg9nbz2z/files/7db621c6-7813-4574-a4ce-e829f83b5a4c/file_downloaded",
         page="https://data.mendeley.com/datasets/fxwg9nbz2z/1",
         cite="Y. Slotboom et al., Chem. Eng. J. 389 (2020) 124181; data doi 10.17632/fxwg9nbz2z.1",
         terms="CC BY 4.0", used_by="methanol_equilibrium.py"),
    dict(to="methanol_kaps/DataInfo.csv",
         url="https://edmond.mpg.de/api/access/datafile/334136",
         page="https://doi.org/10.17617/3.ANXNFF",
         cite="L. Kaps, W. Kortuz, T. Stefanova Wolff, A. Seidel-Morgenstern, Edmond (Max Planck Society), doi 10.17617/3.ANXNFF",
         terms="CC BY 4.0", used_by="ageing_kaps.py"),
]


def main():
    for f in FILES:
        path = os.path.join(HERE, "data", *f["to"].split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"have   {f['to']}  ({os.path.getsize(path):,} bytes)")
            continue
        try:
            req = urllib.request.Request(f["url"], headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as fh:
                fh.write(r.read())
            print(f"got    {f['to']}  ({os.path.getsize(path):,} bytes)")
        except Exception as e:
            print(f"FAILED {f['to']}: {e}\n       download it by hand from {f['page']}")
    print("\nCite when you use them:")
    for f in FILES:
        print(f"  {f['to']:46s} {f['cite']}  [{f['terms']}]")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
