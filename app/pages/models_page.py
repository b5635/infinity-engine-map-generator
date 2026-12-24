"""Models tab: what's here, what's in use, and what else can be downloaded."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFileDialog,
                               QHBoxLayout, QLineEdit, QRadioButton,
                               QScrollArea, QSlider, QVBoxLayout, QWidget)

from ..model import library
from ..model.downloader import download_jobs, sign_in, stored_token
from ..model.library import BaseModel, Style
from ..session import Session
from ..widgets.common import (Card, ProgressRow, ask, button, label, open_path,
                              restyle, row, show_error)
from ..workers.task import run_task


def gb(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


class ModelsPage(QWidget):
    def __init__(self, session: Session):
        super().__init__()
        self.setObjectName("page")
        self.session = session
        self.task = None
        self.status = label("")
        self.unload = button("Free graphics memory", session.unload,
                             "Takes the model off your graphics card, for when "
                             "you want to play a game. It loads again with the "
                             "next map.")
        self.fetch_missing = button(
            "Get missing files", self._get_missing,
            "Downloads the text encoder and shared parts.", primary=True)
        self.progress = ProgressRow()
        self.progress.stop_clicked.connect(self._stop)
        top = Card("Right now").add(
            self.status, row(self.fetch_missing, self.unload), self.progress)

        self.installed = QVBoxLayout()
        self.installed_group = QButtonGroup(self)
        here = Card("Your models", "Pick the one to use.").add(self.installed)
        self.styles = QVBoxLayout()
        self.style_group = QButtonGroup(self)
        self.strength = QSlider(Qt.Horizontal, minimum=0, maximum=150)
        self.strength.setValue(round(session.settings.style_strength * 100))
        self.strength.setToolTip(
            "100% is how the style was trained. Lower lets more of the plain "
            "model through. Above 120% it often breaks.")
        self.strength_text = label("")
        self.strength_text.setFixedWidth(44)
        self.strength.valueChanged.connect(
            lambda v: self.strength_text.setText(f"{v}%"))
        self.strength.sliderReleased.connect(self._style_changed)
        self.strength_text.setText(f"{self.strength.value()}%")
        self.get_style = button("Download the Sigil style", self._get_style)
        looks = Card("Styles", "A style is a small file that gives the model a "
                     "certain look. Switching takes a second.").add(
            self.styles, row(label("Strength"), self.strength,
                             self.strength_text, stretch=False),
            row(self.get_style))

        more = Card("Get more models", "Bigger files look a little better and "
                    "need more graphics memory. A stopped download carries on "
                    "where it was.")
        self.offers = {}
        for variant in session.config.variants:
            box = QComboBox()
            box.setMinimumWidth(300)
            get = button("Download", lambda v=variant: self._download(v))
            self.offers[variant.id] = (box, get)
            box.currentIndexChanged.connect(
                lambda _i, v=variant: self._offer_changed(v))
            more.add(label(variant.name, "title"),
                     label(variant.summary, "help"), row(box, get))
        self.license = label(
            f"License: {session.config.license_name}. "
            f'<a href="{session.config.license_url}">Read it</a>', "help")
        self.license.setOpenExternalLinks(True)
        more.add(self.license)

        self.folders = label("", "help")
        places = Card("Model folders").add(
            self.folders, row(
                button("Add a folder I already have...", self._add_folder,
                       "For example ComfyUI's models folder. Files are used "
                       "where they are, nothing is copied or changed."),
                button("Change download folder...", self._change_folder,
                       "Where new downloads go. Files you have stay put."),
                button("Open folder", self._open_folder),
                button("Look again", session.rescan,
                       "Use this after copying files in by hand.")))
        # The Hugging Face account card is disabled for now: no token input
        # is offered anywhere in the UI. Gated models are handled with the
        # by-hand instructions card below instead.
        # self.token = QLineEdit(placeholderText="hf_...")
        # self.token.setEchoMode(QLineEdit.Password)
        # self.token.setAccessibleName("Hugging Face token")
        # self.sign_button = button("Sign in", self._sign_in)
        # self.signed = label("", "help")
        # account = Card("Hugging Face account", "You don't need one for the "
        #                "downloads above. It's only for a model that asks you "
        #                "to accept a license first.").add(
        #     self.signed, row(self.token, self.sign_button, stretch=False),
        #     label('<a href="https://huggingface.co/settings/tokens">Make a '
        #           "token</a> with Read access and paste it here."))
        # account.findChildren(type(self.signed))[-1].setOpenExternalLinks(True)

        # Placing files by hand: only for the official (gated) base model,
        # which asks for a Hugging Face account. Everything the app downloads
        # itself needs no account. The repos come from config/model.json.
        manual = None
        if session.config.official_base_repo_id:
            official = (f'<a href="https://huggingface.co/'
                        f'{session.config.official_base_repo_id}">'
                        f'{session.config.official_base_repo_id}</a>')
            mirror = (f'<a href="https://huggingface.co/'
                      f'{session.config.base_repo_id}">'
                      f'{session.config.base_repo_id}</a>')
            manual = Card(
                "Get the official base model by hand",
                "Training your own style needs the Klein 9B Base. The "
                "downloads above need no account, but the official Black "
                "Forest Labs page does: sign in there, accept its license, "
                "then copy the files into the models folder yourself.")
            note = label(
                "1. Press <b>Open folder</b> on the Model folders card.<br>"
                f"2. From {official} take <i>vae/</i>, <i>scheduler/</i>, "
                "<i>tokenizer/</i> and <i>transformer/config.json</i>, and "
                "put them in a <b>base</b> subfolder keeping the same "
                f"layout. The ungated mirror {mirror} has the same files "
                "and the buttons above already use it.<br>"
                "3. Model files keep the name they had on Hugging Face, "
                "for example <i>flux-2-klein-base-9b-Q4_K_M.gguf</i>. Drop "
                "one anywhere in the folder, then press <b>Look again</b>.",
                "help")
            note.setOpenExternalLinks(True)
            manual.add(note)

        columns = QHBoxLayout()
        for cards in ((top, here, looks),
                      (more, places, manual) if manual else (more, places)):
            column = QVBoxLayout()
            for card in cards:
                column.addWidget(card)
            column.addStretch(1)
            columns.addLayout(column, 1)
        inner = QWidget()
        inner.setObjectName("page")
        columns.setContentsMargins(14, 14, 14, 14)
        columns.setSpacing(12)
        inner.setLayout(columns)
        area = QScrollArea(widgetResizable=True)
        area.setWidget(inner)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(area)

        for signal in (session.library_changed, session.system_changed,
                       session.engine_changed, session.busy_changed):
            signal.connect(lambda *_a: self.refresh())
        # Skip the stored-token check along with the account card.
        # run_task(lambda _t: stored_token() is not None,
        #          on_done=self._show_token)
        self._fill_offers()
        self.refresh()

    # -- showing -------------------------------------------------------------
    def refresh(self) -> None:
        session, lib = self.session, self.session.library
        gpu = session.system.gpu
        downloading = self.task is not None
        lines = [f"Graphics card: {gpu.summary}" if session.system_known
                 else "Checking your graphics card..."]
        if not session.scanned:
            lines.append("Looking for models...")
        elif not lib.models:
            lines.append("No model yet. Download one on the right, or add a "
                         "folder you already have.")
        elif not lib.ready:
            lines.append("Your model still needs the text encoder or the "
                         "shared parts.")
        elif session.engine:
            lines.append(f"Loaded: {session.engine.model.path.name}")
        else:
            lines.append("Ready. The model loads when you make your first map.")
        restyle(self.status, "good" if session.scanned and lib.ready else "warn",
                "\n".join(lines))
        self.unload.setVisible(session.engine is not None)
        self.unload.setEnabled(not session.busy)
        self.fetch_missing.setVisible(bool(lib.models) and not lib.ready)
        self.fetch_missing.setEnabled(not downloading)
        self._fill_installed()
        self._fill_styles()
        self._fill_offers()
        self.get_style.setVisible(session.scanned and not any(
            s.path.name == session.config.adapter_file for s in lib.styles))
        self.get_style.setEnabled(not downloading)
        self.folders.setText("\n".join(
            [f"Downloads go to {session.model_folders()[0]}"]
            + [f"Also looking in {p}" for p in session.model_folders()[1:]]))

    def _refill(self, layout, group, rows) -> None:
        for old in group.buttons():
            group.removeButton(old)
        while layout.count():
            widget = layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for radio in rows:
            if isinstance(radio, QRadioButton):
                group.addButton(radio)
            layout.addWidget(radio)

    def _fill_installed(self) -> None:
        rows, session = [], self.session
        for model in session.library.models:
            variant = session.config.variant(model.variant)
            quality = next(o.quality for o in variant.options
                           if o.id == model.quant)
            radio = QRadioButton(
                f"{variant.name}, {quality.lower()} quality ({gb(model.size)})")
            radio.setToolTip(f"{variant.summary}\n{model.path}")
            radio.setChecked(model == session.model)
            radio.setEnabled(not session.busy)
            radio.clicked.connect(
                lambda _c=False, m=model: session.choose_model(m))
            rows.append(radio)
        self._refill(self.installed, self.installed_group,
                     rows or [label("None yet.", "help")])

    def _fill_styles(self) -> None:
        rows, session = [], self.session
        for style in [*session.library.styles, None]:
            if style is None:
                radio = QRadioButton("No style (the plain model)")
                radio.setToolTip("Good for things the style never saw, but it "
                                 "looks less like a game map.")
            else:
                radio = QRadioButton(style.name)
                radio.setToolTip(str(style.path) if style.fits else
                                 "Made for another model, so it can't be used "
                                 f"here.\n{style.path}")
            radio.setChecked(style == session.style)
            radio.setEnabled(not session.busy
                             and (style is None or style.fits))
            radio.setProperty("style_key", style.key if style else "")
            radio.clicked.connect(lambda _c=False: self._style_changed())
            rows.append(radio)
        self._refill(self.styles, self.style_group, rows)

    def _style_changed(self) -> None:
        radio = self.style_group.checkedButton()
        style: Style | None = self.session.library.find_style(
            radio.property("style_key")) if radio else None
        self.session.choose_style(style, self.strength.value() / 100)

    def _fill_offers(self) -> None:
        vram = self.session.system.gpu.vram_gb
        for variant in self.session.config.variants:
            box, _get = self.offers[variant.id]
            picked = box.currentData()
            best = self.session.recommended(variant)
            box.blockSignals(True)
            box.clear()
            for option in variant.options:
                note = f"{option.quality} quality, {option.download_gb:.1f} GB"
                if self.session.library.installed(variant.id, option.id):
                    note += ", you have it"
                elif vram and option.min_vram_gb > vram + .5:
                    note += f", needs a {option.min_vram_gb} GB card"
                elif option == best:
                    note += ", best for your card"
                box.addItem(note, option)
            at = next((i for i, o in enumerate(variant.options)
                       if o == (picked if picked and self._touched(variant)
                                else best)), 2)
            box.setCurrentIndex(at)
            box.blockSignals(False)
            self._offer_changed(variant, by_user=False)

    def _touched(self, variant) -> bool:
        return bool(self.offers[variant.id][0].property("touched"))

    def _offer_changed(self, variant, by_user: bool = True) -> None:
        box, get = self.offers[variant.id]
        if by_user:
            box.setProperty("touched", True)
        option = box.currentData()
        have = option and self.session.library.installed(variant.id, option.id)
        get.setText("Installed" if have else "Download")
        get.setEnabled(not have and self.task is None)

    # -- downloads -----------------------------------------------------------
    def _download(self, variant) -> None:
        option = self.offers[variant.id][0].currentData()
        config, lib = self.session.config, self.session.library

        def installed() -> None:
            model = self.session.library.installed(variant.id, option.id)
            if model:
                self.session.choose_model(model)
        self._plan(lambda _t: library.plan_model(config, variant, option, lib,
                                                 stored_token()), installed)

    def _get_missing(self) -> None:
        model = self.session.model
        variant = self.session.variant(model)
        option = next(o for o in variant.options if o.id == model.quant)
        config, lib = self.session.config, self.session.library
        self._plan(lambda _t: library.plan_model(config, variant, option, lib,
                                                 stored_token()))

    def _get_style(self) -> None:
        config = self.session.config
        self._plan(lambda _t: library.plan_style(config, stored_token()))

    def _plan(self, make_plan, after=None) -> None:
        """Look up the real sizes, ask, then download."""
        self.progress.start("Looking up the files")
        self.task = run_task(
            make_plan, on_done=lambda plan: self._confirm(plan, after),
            on_error=self._failed, on_stopped=self._done)
        self.refresh()

    def _confirm(self, plan, after) -> None:
        folder = self.session.settings.resolved_model_dir()
        listing = "\n".join(f"{name}: {gb(size)}" for name, size in plan.parts)
        if not plan.parts or not ask(
                self, "Download", f"{listing}\n\nIn total "
                f"{gb(plan.total_bytes)}, saved in {folder}.", "Download"):
            self._done()
            return

        def fetched(_paths) -> None:
            self._done()
            if after:
                self._after = after
                self.session.library_changed.connect(
                    self._run_after, Qt.SingleShotConnection)
            self.session.rescan()

        def progress(done, total, name) -> None:
            self.progress.update_progress(
                done, total, f"{name}\n{gb(done)} of {gb(total)}")

        self.progress.start("Starting the download")
        self.task = run_task(
            lambda task: download_jobs(
                plan.jobs, folder, stored_token(), task.report,
                lambda: task.should_stop),
            on_done=fetched, on_progress=progress, on_error=self._failed,
            on_stopped=self._done)
        self.refresh()

    def _run_after(self) -> None:
        self._after()

    def _stop(self) -> None:
        if self.task:
            self.task.stop()

    def _done(self) -> None:
        self.task = None
        self.progress.finish()
        self.refresh()

    def _failed(self, exc) -> None:
        self._done()
        show_error(self, exc)

    # -- folders and account -------------------------------------------------
    def _add_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Pick a folder with "
                                                "models")
        if not path:
            return
        dirs = self.session.settings.extra_model_dirs
        if path not in dirs and Path(path) not in self.session.model_folders():
            dirs.append(path)
            self.session.save()
        self.session.rescan()

    def _change_folder(self) -> None:
        from ..settings.app_settings import remember_model_dir

        old = str(self.session.settings.resolved_model_dir())
        path = QFileDialog.getExistingDirectory(
            self, "Where should downloads go?", old)
        if path and Path(path) != Path(old):
            remember_model_dir(path)
            settings = self.session.settings
            settings.model_dir = path
            # Keep using what's in the old folder.
            if old not in settings.extra_model_dirs:
                settings.extra_model_dirs.append(old)
            self.session.save()
            self.session.rescan()

    def _open_folder(self) -> None:
        folder = self.session.settings.resolved_model_dir()
        folder.mkdir(parents=True, exist_ok=True)
        open_path(folder)

    # Sign-in helpers disabled along with the Hugging Face account card.
    # def _show_token(self, signed: bool) -> None:
    #     self.signed.setText("You're signed in." if signed
    #                         else "You're not signed in.")
    #
    # def _sign_in(self) -> None:
    #     token = self.token.text().strip()
    #     if not token:
    #         self.signed.setText("Paste your token first.")
    #         return
    #     self.sign_button.setEnabled(False)
    #
    #     def done(name) -> None:
    #         self.token.clear()
    #         self.signed.setText(f"Signed in as {name}.")
    #     run_task(lambda _t: sign_in(token), on_done=done,
    #              on_error=lambda exc: show_error(self, exc),
    #              on_finished=lambda: self.sign_button.setEnabled(True))
