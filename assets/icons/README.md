# Icons

`app_icon.png` is a **placeholder** window icon (generated programmatically:
a sigil-ring motif on a dark field). It is wired in `app/main.py` via
`QApplication.setWindowIcon`.

Replace it with a designed icon when one is available (256x256 PNG works for
the window icon; for a packaged `.exe` you would also need a multi-resolution
`.ico`). Keep the filename `app_icon.png` or update the path in `main.py`.