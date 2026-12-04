"""
Prints the poster to an A0 portrait PDF with the Chrome or Edge that is already on the computer:

    python poster/make_poster_figures.py     # the figures (only after the results changed)
    python poster/build_poster.py            # poster/ACOD310_poster_A0.pdf and a preview, poster/preview.png

The poster is poster/poster.html: plain HTML and CSS, sized in millimetres and points (841 x 1189 mm).
Change the text there, run this again, and look at preview.png: anything that no longer fits shows as text
running into the footer or cut off at the bottom of the page.
"""
import os
import sys
import shutil
import tempfile
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "ACOD310_poster_A0.pdf")
PNG = os.path.join(HERE, "preview.png")
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium", "chromium-browser", "msedge"]
W_PX, H_PX = 3179, 4494                                          # 841 x 1189 mm at the 96 px per inch of CSS


def browser():
    for b in BROWSERS:
        if os.path.exists(b) or shutil.which(b):
            return b if os.path.exists(b) else shutil.which(b)
    raise SystemExit("No Chrome or Edge found. Open poster/poster.html in a browser and print it to PDF: paper size A0, no margins, background graphics on.")


def main():
    exe = browser()
    url = "file:///" + os.path.join(HERE, "poster.html").replace("\\", "/")
    with tempfile.TemporaryDirectory() as prof:
        common = [exe, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars", f"--user-data-dir={prof}"]
        subprocess.run(common + ["--no-pdf-header-footer", "--virtual-time-budget=5000", f"--print-to-pdf={PDF}", url], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(common + [f"--window-size={W_PX},{H_PX}", "--virtual-time-budget=5000", f"--screenshot={PNG}", url], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"{PDF}  ({os.path.getsize(PDF) / 1e6:.1f} MB)")
    try:
        from pypdf import PdfReader
        r = PdfReader(PDF)
        box = r.pages[0].mediabox
        w, h = float(box.width) / 72 * 25.4, float(box.height) / 72 * 25.4
        fonts = set()
        for page in r.pages:
            for f in (page.get("/Resources", {}).get("/Font", {}) or {}).values():
                fonts.add(str(f.get_object().get("/BaseFont", "?")))
        print(f"   pages: {len(r.pages)}   size: {w:.0f} x {h:.0f} mm   " + ("A0 portrait, one page: ready to upload" if len(r.pages) == 1 and abs(w - 841) < 2 and abs(h - 1189) < 2
                                                                            else "NOT one A0 portrait page: something overflows or the page size was not taken"))
        if fonts:
            print("   fonts in the file: " + ", ".join(sorted(fonts)))
    except ImportError:
        print("   (pip install pypdf to have the page size checked here)")
    print(f"{PNG}  (a picture of the whole poster, to look at)")


if __name__ == "__main__":
    sys.exit(main())
