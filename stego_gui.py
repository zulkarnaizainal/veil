import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import ai_detector as detector
import server_stego as stego

# Modern UI Color Palette (Dark Theme)
COLORS = {
    "background": "#0d1117",
    "panel": "#161b22",
    "panel_border": "#30363d",
    "panel_hover": "#21262d",
    "text": "#f0f6fc",
    "muted": "#8b949e",
    "accent": "#2f81f7",
    "accent_hover": "#58a6ff",
    "input": "#090d11",
    "input_border": "#30363d",
    "success": "#3fb950",
    "warning": "#d29922",
    "error": "#f85149",
}


def _resolve_model_option(model_text, context_size):
    model_text = str(model_text).strip()
    if not model_text:
        raise ValueError("Select a model or enter a GGUF model path.")
    if context_size < 1:
        raise ValueError("Context size must be greater than zero.")
    if stego.is_gpt2_large(model_text):
        if context_size > 1024:
            raise ValueError("GPT-2 Large supports a maximum context size of 1024 tokens.")
        return stego.GPT2_LARGE_ID

    model_path = Path(model_text).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    return model_path


class StegoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Veil — Local Text Steganography Studio")
        self.root.geometry("1180x920")
        self.root.minsize(900, 720)
        self.root.configure(bg=COLORS["background"])

        self.result_queue = queue.Queue()
        self.is_busy = False
        self.huggingface_download_confirmed = False

        # Form State Variables
        self.model_path = tk.StringVar(value=str(stego.DEFAULT_MODEL))
        self.gpu_layers = tk.StringVar(value="5")
        self.context_size = tk.StringVar(value="1024")
        self.seed = tk.StringVar(value="0")
        self.continuation_tokens = tk.StringVar(value="20")
        self.status = tk.StringVar(value="Ready • Local & Private processing active")

        self._configure_styles()
        self._build_layout()

    def _configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")

        # Global Defaults
        style.configure(
            ".",
            background=COLORS["background"],
            foreground=COLORS["text"],
            font=("Segoe UI", 10),
        )

        # Custom Panels & Cards
        style.configure("TFrame", background=COLORS["background"])
        style.configure(
            "Card.TFrame",
            background=COLORS["panel"],
            relief="solid",
            borderwidth=1,
            bordercolor=COLORS["panel_border"],
        )

        # Labels
        style.configure("TLabel", background=COLORS["background"], foreground=COLORS["text"])
        style.configure("Card.TLabel", background=COLORS["panel"], foreground=COLORS["text"])
        style.configure("Muted.TLabel", background=COLORS["background"], foreground=COLORS["muted"])
        style.configure("CardMuted.TLabel", background=COLORS["panel"], foreground=COLORS["muted"])
        
        style.configure(
            "HeaderTitle.TLabel",
            background=COLORS["background"],
            foreground=COLORS["text"],
            font=("Segoe UI", 20, "bold"),
        )
        style.configure(
            "SectionTitle.TLabel",
            background=COLORS["panel"],
            foreground=COLORS["accent"],
            font=("Segoe UI", 11, "bold"),
        )

        # Tabs / Notebook
        style.configure(
            "TNotebook",
            background=COLORS["background"],
            borderwidth=0,
            tabmargins=[0, 10, 0, 0],
        )
        style.configure(
            "TNotebook.Tab",
            background=COLORS["panel"],
            foreground=COLORS["muted"],
            padding=[20, 10],
            borderwidth=0,
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["panel_border"])],
            foreground=[("selected", COLORS["text"])],
        )

        # Form Controls
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["input"],
            background=COLORS["panel_border"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["text"],
            padding=6,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["input"])],
            foreground=[("readonly", COLORS["text"])],
        )

        style.configure(
            "TEntry",
            fieldbackground=COLORS["input"],
            foreground=COLORS["text"],
            insertcolor=COLORS["text"],
            padding=6,
        )
        style.configure(
            "TSpinbox",
            fieldbackground=COLORS["input"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["text"],
            padding=5,
        )

        # Buttons
        style.configure(
            "TButton",
            background=COLORS["panel_border"],
            foreground=COLORS["text"],
            padding=[14, 8],
            borderwidth=0,
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "TButton",
            background=[("active", COLORS["panel_hover"]), ("disabled", COLORS["panel"])],
            foreground=[("disabled", COLORS["muted"])],
        )

        style.configure(
            "Primary.TButton",
            background=COLORS["accent"],
            foreground="#ffffff",
            padding=[20, 10],
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "Primary.TButton",
            background=[("active", COLORS["accent_hover"]), ("disabled", COLORS["panel_border"])],
            foreground=[("disabled", COLORS["muted"])],
        )

        style.configure(
            "Horizontal.TProgressbar",
            troughcolor=COLORS["panel"],
            background=COLORS["accent"],
            borderwidth=0,
        )
        style.configure(
            "Detector.Treeview",
            background=COLORS["input"],
            fieldbackground=COLORS["input"],
            foreground=COLORS["text"],
            rowheight=24,
        )
        style.configure(
            "Detector.Treeview.Heading",
            background=COLORS["panel_border"],
            foreground=COLORS["text"],
        )
        style.map(
            "Detector.Treeview",
            background=[("selected", COLORS["accent"])],
            foreground=[("selected", "#ffffff")],
        )

    def _build_layout(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        main_wrapper = ttk.Frame(self.root, padding=(24, 20))
        main_wrapper.grid(sticky="nsew")
        main_wrapper.columnconfigure(0, weight=1)
        main_wrapper.rowconfigure(2, weight=1)

        # Top Header Bar
        self._build_header(main_wrapper)

        # Model & Engine Config (Sticky Card)
        self._build_settings_card(main_wrapper)

        # Main Workflow Notebook (Tabs)
        self._build_workflow_tabs(main_wrapper)

        # Bottom Status Bar
        self._build_status_bar(main_wrapper)

    def _build_header(self, parent):
        header = ttk.Frame(parent)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        header.columnconfigure(0, weight=1)

        title_frame = ttk.Frame(header)
        title_frame.grid(row=0, column=0, sticky="w")

        # Brand Icon Badge
        tk.Label(
            title_frame,
            text="V",
            bg=COLORS["accent"],
            fg="#ffffff",
            font=("Segoe UI", 14, "bold"),
            width=3,
            pady=4,
        ).pack(side="left", padx=(0, 12))

        labels_frame = ttk.Frame(title_frame)
        labels_frame.pack(side="left")

        ttk.Label(labels_frame, text="VEIL local text studio", style="HeaderTitle.TLabel").pack(anchor="w")
        ttk.Label(
            labels_frame,
            text="Secure text steganography powered by local LLM sampling",
            style="Muted.TLabel",
        ).pack(anchor="w")

        # Status Tag
        tk.Label(
            header,
            text="🔒 LOCAL ANALYSIS",
            bg=COLORS["panel_border"],
            fg=COLORS["success"],
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=6,
        ).grid(row=0, column=1, sticky="e")

    def _build_settings_card(self, parent):
        card = ttk.Frame(parent, style="Card.TFrame", padding=(16, 14))
        card.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        card.columnconfigure(1, weight=1)
        card.columnconfigure(3, weight=1)

        # Title
        ttk.Label(card, text="ENGINE & MODEL CONFIGURATION", style="SectionTitle.TLabel").grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0, 10)
        )

        # Row 1: Encoding method & model path
        ttk.Label(card, text="Encoding Method", style="CardMuted.TLabel").grid(row=1, column=0, sticky="w", padx=(0, 8))
        ttk.Label(card, text="Arithmetic coding", style="Card.TLabel").grid(
            row=1, column=1, sticky="w", padx=(0, 16)
        )

        ttk.Label(card, text="Model (GGUF or Hugging Face)", style="CardMuted.TLabel").grid(row=1, column=2, sticky="w", padx=(0, 8))
        model_row = ttk.Frame(card, style="Card.TFrame")
        model_row.grid(row=1, column=3, sticky="ew")
        model_row.columnconfigure(0, weight=1)

        ttk.Combobox(
            model_row,
            textvariable=self.model_path,
            values=(str(stego.DEFAULT_MODEL), stego.GPT2_LARGE_ID),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(model_row, text="Browse…", command=self._browse_model).grid(row=0, column=1)

        # Row 2: Parameters (GPU & Context)
        params_frame = ttk.Frame(card, style="Card.TFrame")
        params_frame.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(10, 0))

        ttk.Label(params_frame, text="GPU Offload Layers:", style="CardMuted.TLabel").pack(side="left", padx=(0, 6))
        ttk.Spinbox(params_frame, from_=0, to=256, textvariable=self.gpu_layers, width=6).pack(side="left", padx=(0, 20))

        ttk.Label(params_frame, text="Context Window:", style="CardMuted.TLabel").pack(side="left", padx=(0, 6))
        ttk.Spinbox(params_frame, from_=128, to=131072, increment=128, textvariable=self.context_size, width=8).pack(
            side="left", padx=(0, 20)
        )

        method_description = ttk.Label(
            card,
            text=(
                "Decoding requires the same model, source prompt, and context settings "
                "used during encoding."
            ),
            style="CardMuted.TLabel",
            foreground=COLORS["accent_hover"],
        )
        method_description.grid(
            row=3, column=0, columnspan=4, sticky="w", pady=(8, 0)
        )

    def _build_workflow_tabs(self, parent):
        self.notebook = ttk.Notebook(parent)
        self.notebook.grid(row=2, column=0, sticky="nsew")

        encode_tab = ttk.Frame(self.notebook, style="Card.TFrame", padding=16)
        decode_tab = ttk.Frame(self.notebook, style="Card.TFrame", padding=16)
        detector_tab = ttk.Frame(self.notebook, style="Card.TFrame", padding=16)

        self.notebook.add(encode_tab, text=" Encode Secret Message ")
        self.notebook.add(decode_tab, text=" Decode Cover Text ")
        self.notebook.add(detector_tab, text=" Human vs AI Detector ")

        self._build_encode_tab(encode_tab)
        self._build_decode_tab(decode_tab)
        self._build_detector_tab(detector_tab)

    def _build_detector_tab(self, tab):
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        scroll_canvas = tk.Canvas(
            tab,
            background=COLORS["panel"],
            highlightthickness=0,
            borderwidth=0,
        )
        scroll_canvas.grid(row=0, column=0, sticky="nsew")
        vertical_scroll = ttk.Scrollbar(
            tab,
            orient="vertical",
            command=scroll_canvas.yview,
        )
        vertical_scroll.grid(row=0, column=1, sticky="ns")
        scroll_canvas.configure(yscrollcommand=vertical_scroll.set)
        content = ttk.Frame(scroll_canvas, style="Card.TFrame", padding=16)
        content.columnconfigure(0, weight=1)
        content_window = scroll_canvas.create_window(
            (0, 0),
            window=content,
            anchor="nw",
        )
        content.bind(
            "<Configure>",
            lambda _event: scroll_canvas.configure(
                scrollregion=scroll_canvas.bbox("all")
            ),
        )
        scroll_canvas.bind(
            "<Configure>",
            lambda event: scroll_canvas.itemconfigure(
                content_window,
                width=event.width,
            ),
        )

        ttk.Label(
            content,
            text="Human vs AI text detector",
            style="SectionTitle.TLabel",
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            content,
            text=(
                "The Lukkinen three-model academic-text ensemble downloads on "
                "first analysis (about 2.2 GB) and then runs locally. Install "
                "optional dependencies with "
                "`python -m pip install -r requirements-detector.txt`. Use the "
                "right-side scrollbar to reach the classification chart and metrics."
            ),
            style="CardMuted.TLabel",
            wraplength=800,
            justify="left",
        ).grid(row=1, column=0, sticky="ew", pady=(6, 12))

        ttk.Label(
            content,
            text="Text to analyze",
            style="CardMuted.TLabel",
        ).grid(row=2, column=0, sticky="w", pady=(0, 4))

        text_frame, self.detector_input = self._create_text_editor(content, height=6)
        text_frame.grid(row=3, column=0, sticky="nsew")

        actions = ttk.Frame(content, style="Card.TFrame", padding=(12, 10))
        actions.grid(row=4, column=0, sticky="ew", pady=(12, 10))
        actions.columnconfigure(0, weight=1)
        ttk.Label(
            actions,
            text="Model: Lukkinen academic ensemble",
            style="CardMuted.TLabel",
        ).grid(row=0, column=0, sticky="w")
        self.detector_analyze_button = ttk.Button(
            actions,
            text="Analyze text",
            style="Primary.TButton",
            command=self._start_detector_analysis,
        )
        self.detector_analyze_button.grid(row=0, column=1, sticky="e")

        result_card = ttk.Frame(content, style="Card.TFrame", padding=(12, 10))
        result_card.grid(row=5, column=0, sticky="ew")
        result_card.columnconfigure(0, weight=1)
        self.detector_result = ttk.Label(
            result_card,
            text="Lukkinen academic ensemble ready",
            style="SectionTitle.TLabel",
        )
        self.detector_result.grid(row=0, column=0, sticky="w")
        self.detector_result_detail = ttk.Label(
            result_card,
            text=(
                "First use downloads three models (about 2.2 GB total); inference "
                "then runs locally. Intended for English academic prose of at least "
                "40 words per paragraph. Its score is threshold-relative, not a "
                "probability or proof of authorship."
            ),
            style="CardMuted.TLabel",
            wraplength=800,
            justify="left",
        )
        self.detector_result_detail.grid(row=1, column=0, sticky="w", pady=(5, 0))

        graph_card = ttk.Frame(content, style="Card.TFrame", padding=(10, 8))
        graph_card.grid(row=6, column=0, sticky="ew", pady=(10, 0))
        graph_card.columnconfigure(0, weight=1)
        ttk.Label(
            graph_card,
            text="Paragraph classification",
            style="SectionTitle.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 5))
        graph_frame = ttk.Frame(graph_card, style="Card.TFrame")
        graph_frame.grid(row=1, column=0, sticky="ew")
        graph_frame.columnconfigure(0, weight=1)
        self.detector_graph = tk.Canvas(
            graph_frame,
            height=320,
            background=COLORS["input"],
            highlightthickness=1,
            highlightbackground=COLORS["panel_border"],
            borderwidth=0,
        )
        self.detector_graph.grid(row=0, column=0, sticky="ew")
        self.detector_graph.create_text(
            20,
            28,
            text="Analyze text to show paragraph classifications.",
            anchor="w",
            fill=COLORS["muted"],
            font=("Segoe UI", 10),
        )

        score_card = ttk.Frame(content, style="Card.TFrame", padding=(10, 8))
        score_card.grid(row=7, column=0, sticky="ew", pady=(8, 0))
        score_card.columnconfigure(0, weight=1)
        ttk.Label(
            score_card,
            text="Threshold score by paragraph",
            style="SectionTitle.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 5))
        score_frame = ttk.Frame(score_card, style="Card.TFrame")
        score_frame.grid(row=1, column=0, sticky="ew")
        score_frame.columnconfigure(0, weight=1)
        self.detector_score_graph = tk.Canvas(
            score_frame,
            height=270,
            background=COLORS["input"],
            highlightthickness=1,
            highlightbackground=COLORS["panel_border"],
            borderwidth=0,
        )
        self.detector_score_graph.grid(row=0, column=0, sticky="ew")
        score_scroll = ttk.Scrollbar(
            score_frame,
            orient="horizontal",
            command=self.detector_score_graph.xview,
        )
        score_scroll.grid(row=1, column=0, sticky="ew")
        self.detector_score_graph.configure(xscrollcommand=score_scroll.set)
        self.detector_score_graph.create_text(
            20,
            28,
            text="Analyze text to show per-paragraph threshold scores.",
            anchor="w",
            fill=COLORS["muted"],
            font=("Segoe UI", 10),
        )

        table_frame = ttk.Frame(content, style="Card.TFrame")
        table_frame.grid(row=8, column=0, sticky="ew", pady=(8, 0))
        table_frame.columnconfigure(0, weight=1)
        columns = (
            "epoch",
            "train_loss",
            "train_accuracy",
            "validation_loss",
            "validation_accuracy",
            "precision",
            "recall",
            "f1",
        )
        self.detector_metrics_table = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            height=4,
            style="Detector.Treeview",
        )
        headings = {
            "epoch": "Epoch",
            "train_loss": "Train loss",
            "train_accuracy": "Train acc.",
            "validation_loss": "Val. loss",
            "validation_accuracy": "Val. acc.",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
        }
        widths = {
            "epoch": 52,
            "train_loss": 82,
            "train_accuracy": 82,
            "validation_loss": 82,
            "validation_accuracy": 82,
            "precision": 82,
            "recall": 82,
            "f1": 64,
        }
        for column in columns:
            self.detector_metrics_table.heading(column, text=headings[column])
            self.detector_metrics_table.column(
                column,
                width=widths[column],
                minwidth=widths[column],
                anchor="center",
                stretch=False,
            )
        self.detector_metrics_table.grid(row=0, column=0, sticky="ew")
        table_vertical = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=self.detector_metrics_table.yview,
        )
        table_vertical.grid(row=0, column=1, sticky="ns")
        table_scroll = ttk.Scrollbar(
            table_frame,
            orient="horizontal",
            command=self.detector_metrics_table.xview,
        )
        table_scroll.grid(row=1, column=0, sticky="ew")
        self.detector_metrics_table.configure(
            xscrollcommand=table_scroll.set,
            yscrollcommand=table_vertical.set,
        )

    def _build_encode_tab(self, tab):
        tab.columnconfigure(0, weight=1)
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(1, weight=1)

        # Section Headers
        prompt_header = ttk.Frame(tab, style="Card.TFrame")
        prompt_header.grid(row=0, column=0, sticky="ew", padx=(0, 8), pady=(0, 6))
        ttk.Label(
            prompt_header,
            text="1. Context Passage (text continues from here)",
            style="SectionTitle.TLabel",
        ).pack(side="left")
        ttk.Button(
            prompt_header,
            text="Prompt Guide",
            command=self._show_prompt_guide,
        ).pack(side="right")
        ttk.Label(tab, text="2. Secret Message to Hide", style="SectionTitle.TLabel").grid(
            row=0, column=1, sticky="w", padx=(8, 0), pady=(0, 6)
        )

        # Text Inputs
        prompt_frame, self.prompt_text = self._create_text_editor(tab, height=6)
        prompt_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        self.prompt_text.insert("1.0", stego.DEFAULT_PROMPT)

        message_frame, self.message_text = self._create_text_editor(tab, height=6)
        message_frame.grid(row=1, column=1, sticky="nsew", padx=(8, 0))
        self._set_placeholder(self.message_text, "Type your secret message here...")

        # Advanced Sampling Options Bar
        opts_card = ttk.Frame(tab, style="Card.TFrame", padding=(12, 10))
        opts_card.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(12, 12))
        opts_card.columnconfigure(1, weight=1)
        opts_card.columnconfigure(3, weight=1)
        opts_card.columnconfigure(5, weight=1)

        ttk.Label(opts_card, text="Random Seed", style="CardMuted.TLabel").grid(row=0, column=0, padx=(0, 6))
        ttk.Entry(opts_card, textvariable=self.seed, width=8).grid(row=0, column=1, sticky="w", padx=(0, 16))

        ttk.Label(
            opts_card,
            text="Extra Tokens (0 = shortest)",
            style="CardMuted.TLabel",
        ).grid(row=0, column=2, padx=(0, 6))
        ttk.Entry(opts_card, textvariable=self.continuation_tokens, width=8).grid(
            row=0, column=3, sticky="w"
        )

        # Save File Destination & Action
        bottom_row = ttk.Frame(tab, style="Card.TFrame")
        bottom_row.grid(row=3, column=0, columnspan=2, sticky="ew")
        bottom_row.columnconfigure(1, weight=1)

        ttk.Label(bottom_row, text="Output Cover File:", style="CardMuted.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.output_path = tk.StringVar(value=str(Path.cwd() / "stego_cover.txt"))
        ttk.Entry(bottom_row, textvariable=self.output_path).grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(bottom_row, text="Browse Output…", command=self._browse_output).grid(row=0, column=2, padx=(0, 12))

        self.encode_button = ttk.Button(
            bottom_row,
            text="✦ Encode & Save Cover Text",
            style="Primary.TButton",
            command=self._start_encode,
        )
        self.encode_button.grid(row=0, column=3, sticky="e")

    def _build_decode_tab(self, tab):
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        # Cover Text Section Header & File Loader
        header_frame = ttk.Frame(tab, style="Card.TFrame")
        header_frame.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        header_frame.columnconfigure(0, weight=1)

        ttk.Label(header_frame, text="1. Encoded Cover Text", style="SectionTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Button(header_frame, text="Load Text File…", command=self._load_cover).grid(row=0, column=1, sticky="e")

        cover_frame, self.cover_text = self._create_text_editor(tab, height=8)
        cover_frame.grid(row=1, column=0, sticky="nsew")

        # Original Prompt Frame
        prompt_card = ttk.Frame(tab, style="Card.TFrame")
        prompt_card.grid(row=2, column=0, sticky="ew", pady=(12, 12))
        prompt_card.columnconfigure(0, weight=1)

        ttk.Label(
            prompt_card,
            text="2. Matching Source Prompt (Must match original draft)",
            style="SectionTitle.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))

        decode_p_frame, self.decode_prompt = self._create_text_editor(prompt_card, height=3)
        decode_p_frame.grid(row=1, column=0, sticky="ew")
        self.decode_prompt.insert("1.0", stego.DEFAULT_PROMPT)

        # Action Bar
        action_bar = ttk.Frame(tab, style="Card.TFrame")
        action_bar.grid(row=3, column=0, sticky="ew", pady=(0, 12))
        action_bar.columnconfigure(0, weight=1)

        self.decode_button = ttk.Button(
            action_bar,
            text="🔓 Recover Hidden Message",
            style="Primary.TButton",
            command=self._start_decode,
        )
        self.decode_button.grid(row=0, column=1, sticky="e")

        # Decoded Output Area
        output_card = ttk.Frame(tab, style="Card.TFrame")
        output_card.grid(row=4, column=0, sticky="ew")
        output_card.columnconfigure(0, weight=1)

        ttk.Label(output_card, text="Recovered Message Result", style="SectionTitle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 4)
        )
        decoded_frame, self.decoded_message = self._create_text_editor(output_card, height=3)
        decoded_frame.grid(row=1, column=0, sticky="ew")
        self.decoded_message.configure(state="disabled")

        self.copy_button = ttk.Button(output_card, text="Copy to Clipboard", command=self._copy_decoded)
        self.copy_button.grid(row=2, column=0, sticky="e", pady=(6, 0))

    def _build_status_bar(self, parent):
        footer = ttk.Frame(parent)
        footer.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        footer.columnconfigure(0, weight=1)

        ttk.Label(footer, textvariable=self.status, style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=140, style="Horizontal.TProgressbar")
        self.progress.grid(row=0, column=1, sticky="e")

    @staticmethod
    def _create_text_editor(parent, height=6):
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        text = tk.Text(
            frame,
            height=height,
            wrap="word",
            undo=True,
            bg=COLORS["input"],
            fg=COLORS["text"],
            insertbackground=COLORS["accent"],
            selectbackground=COLORS["accent"],
            selectforeground="#ffffff",
            relief="solid",
            borderwidth=1,
            highlightthickness=0,
            padx=10,
            pady=8,
            font=("Consolas", 10) if height <= 4 else ("Segoe UI", 10),
        )
        text.grid(row=0, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        text.configure(yscrollcommand=scrollbar.set)
        return frame, text

    def _set_placeholder(self, widget, placeholder_text):
        widget.insert("1.0", placeholder_text)
        widget.configure(fg=COLORS["muted"])

        def on_focus_in(event):
            if widget.get("1.0", "end-1c") == placeholder_text:
                widget.delete("1.0", "end")
                widget.configure(fg=COLORS["text"])

        def on_focus_out(event):
            if not widget.get("1.0", "end-1c").strip():
                widget.insert("1.0", placeholder_text)
                widget.configure(fg=COLORS["muted"])

        widget.bind("<FocusIn>", on_focus_in)
        widget.bind("<FocusOut>", on_focus_out)

    def _browse_model(self):
        selected = filedialog.askopenfilename(
            title="Select GGUF Model File",
            filetypes=(("GGUF Models", "*.gguf"), ("All Files", "*.*")),
        )
        if selected:
            self.model_path.set(selected)

    def _browse_output(self):
        selected = filedialog.asksaveasfilename(
            title="Save Cover Text File",
            initialfile="stego_cover.txt",
            defaultextension=".txt",
            filetypes=(("Text Files", "*.txt"), ("All Files", "*.*")),
        )
        if selected:
            self.output_path.set(selected)

    def _load_cover(self):
        selected = filedialog.askopenfilename(
            title="Open Cover File",
            filetypes=(("Text Files", "*.txt"), ("All Files", "*.*")),
        )
        if not selected:
            return
        try:
            content = Path(selected).read_text(encoding="utf-8")
            self.cover_text.delete("1.0", "end")
            self.cover_text.insert("1.0", content)
            self.status.set(f"Loaded cover: {Path(selected).name}")
        except Exception as error:
            messagebox.showerror("File Error", f"Unable to read file: {error}", parent=self.root)

    def _common_options(self):
        try:
            gpu_layers = int(self.gpu_layers.get())
            context_size = int(self.context_size.get())
        except ValueError as error:
            raise ValueError("GPU layers and context size must be valid integers.") from error

        return {
            "model": _resolve_model_option(self.model_path.get(), context_size),
            "gpu_layers": gpu_layers,
            "context_size": context_size,
        }

    def _start_encode(self):
        try:
            options = self._common_options()
            options["prompt"] = self.prompt_text.get("1.0", "end-1c").strip()
            message = self.message_text.get("1.0", "end-1c").strip()
            output_path = Path(self.output_path.get().strip()).expanduser()

            if not options["prompt"]:
                raise ValueError("Source prompt draft cannot be empty.")
            if not message or message == "Type your secret message here...":
                raise ValueError("Secret message cannot be empty.")
            options["message"] = message
            options["seed"] = int(self.seed.get())
            options["output_path"] = output_path
            options["continuation_tokens"] = int(self.continuation_tokens.get())

        except Exception as error:
            messagebox.showerror("Validation Error", str(error), parent=self.root)
            return

        self.decode_prompt.delete("1.0", "end")
        self.decode_prompt.insert("1.0", options["prompt"])
        self._run_in_background("encode", options)

    def _start_decode(self):
        try:
            options = self._common_options()
            options["cover"] = self.cover_text.get("1.0", "end-1c").strip()
            options["prompt"] = self.decode_prompt.get("1.0", "end-1c").strip()

            if not options["cover"]:
                raise ValueError("Cover text input cannot be empty.")
            if not options["prompt"]:
                raise ValueError("Matching source prompt draft cannot be empty.")
        except Exception as error:
            messagebox.showerror("Validation Error", str(error), parent=self.root)
            return

        self._run_in_background("decode", options)

    def _run_in_background(self, operation, options):
        if self.is_busy:
            return
        self.is_busy = True
        self._set_action_state("disabled")
        self.progress.start(10)
        if operation == "detector_analyze":
            self.status.set("Analyzing text locally…")
        else:
            self.status.set("Processing steganography task locally...")

        def work():
            try:
                if operation == "encode":
                    result = self._encode(options)
                elif operation == "decode":
                    result = self._decode(options)
                elif operation == "detector_analyze":
                    result = detector.analyze_text(
                        options["text"],
                        progress=lambda message: self.result_queue.put(
                            ("progress", operation, message)
                        ),
                    )
                else:
                    raise ValueError(f"Unknown operation: {operation}")
                self.result_queue.put((True, operation, result))
            except Exception as error:
                self.result_queue.put((False, operation, error))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(100, self._poll_result)

    @staticmethod
    def _encode(options):
        encoded, local_model = stego._arithmetic_encode_message(
            options["prompt"],
            options["message"],
            options["model"],
            options["gpu_layers"],
            options["context_size"],
        )

        context_prefix = stego._prepare_prompt(options["prompt"], options["model"])
        cover = stego.continue_cover_text(
            local_model,
            encoded,
            options["continuation_tokens"],
            seed=options["seed"],
            n_ctx=options["context_size"],
            context_prefix=context_prefix,
        )
        options["output_path"].write_text(cover, encoding="utf-8")
        return cover, options["output_path"]

    @staticmethod
    def _decode(options):
        return stego._arithmetic_decode_message(
            options["prompt"],
            options["cover"],
            options["model"],
            options["gpu_layers"],
            options["context_size"],
        )

    def _poll_result(self):
        try:
            message = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_result)
            return

        if message[0] == "progress":
            self.status.set(message[2])
            self.root.after(100, self._poll_result)
            return

        success, operation, result = message
        self.is_busy = False
        self.progress.stop()
        self._set_action_state("normal")

        if not success:
            self.status.set("Error completing task.")
            messagebox.showerror("Execution Error", str(result), parent=self.root)
            return

        if operation == "encode":
            cover, output_path = result
            self.status.set(f"Cover text saved to: {output_path}")
            self._show_cover_result(cover)
        elif operation == "decode":
            self.decoded_message.configure(state="normal")
            self.decoded_message.delete("1.0", "end")
            self.decoded_message.insert("1.0", result)
            self.decoded_message.configure(state="disabled")
            self.status.set("Secret message successfully decoded!")
        elif operation == "detector_analyze" and result.get("backend") == "lukkinen":
            score = result["score"]
            self.detector_result.configure(
                text=(
                    f"Estimate: {result['label']}  ·  "
                    f"strongest ensemble score {score:.2f}"
                )
            )
            detail = (
                "Scores are normalized against the published uncertain (0) and "
                "AI (1) thresholds; they are not probabilities. "
                f"Analyzed {result['token_count']:,} tokens in "
                f"{len(result['chunks'])} paragraphs on {result['device']}."
            )
            if result["skipped_paragraphs"]:
                detail += (
                    f" Skipped {result['skipped_paragraphs']} paragraph(s) "
                    "that did not meet the model's length/prose requirements."
                )
            detail += (
                " This detector was trained for English academic text; "
                "out-of-domain results may be unreliable and are not proof of authorship."
            )
            self.detector_result_detail.configure(text=detail)
            self._draw_analysis_chart(result)
            self.status.set("Text analysis complete")
        else:
            self.status.set("Error completing task.")
            messagebox.showerror(
                "Execution Error",
                "The task returned an unsupported result format.",
                parent=self.root,
            )

    def _set_metrics_table(self, columns, rows):
        self.detector_metrics_table.configure(
            columns=tuple(column[0] for column in columns)
        )
        for column, heading, width in columns:
            self.detector_metrics_table.heading(column, text=heading)
            self.detector_metrics_table.column(
                column,
                width=width,
                minwidth=width,
                anchor="center" if column != "excerpt" else "w",
                stretch=False,
            )
        self.detector_metrics_table.delete(
            *self.detector_metrics_table.get_children()
        )
        for row in rows:
            self.detector_metrics_table.insert(
                "",
                "end",
                values=tuple(row[column[0]] for column in columns),
            )






    def _draw_analysis_chart(self, result):
        chunks = result["chunks"]
        rows = [
            {
                "segment": f"Paragraph {chunk['index']}",
                "tokens": f"{chunk['start_token']}-{chunk['end_token']}",
                "ai_score": f"{chunk['score']:.2f}",
                "excerpt": chunk["excerpt"],
            }
            for chunk in chunks
        ]
        self._set_metrics_table(
            (
                ("segment", "Paragraph", 100),
                ("tokens", "Token range", 92),
                ("ai_score", "Threshold score", 110),
                ("excerpt", "Text excerpt", 420),
            ),
            rows,
        )

        self._draw_score_chart(chunks)

        canvas = self.detector_graph
        canvas.delete("all")
        canvas.update_idletasks()
        width = max(canvas.winfo_width(), 560)
        height = max(canvas.winfo_height(), 320)
        canvas.configure(scrollregion=(0, 0, width, height))
        canvas.create_text(
            16,
            14,
            text="Share of analyzed paragraphs by detector label",
            anchor="nw",
            fill=COLORS["muted"],
            font=("Segoe UI", 9),
        )

        categories = (
            ("Human-written", COLORS["success"]),
            ("Uncertain", COLORS["warning"]),
            ("AI-generated", COLORS["error"]),
        )
        counts = {
            label: sum(chunk["label"] == label for chunk in chunks)
            for label, _color in categories
        }
        total = sum(counts.values())
        pie_size = min(240, height - 76, width // 2)
        left = 32
        top = (height - pie_size) // 2 + 12
        right = left + pie_size
        bottom = top + pie_size
        angle = 90
        for label, color in categories:
            count = counts[label]
            if not count:
                continue
            extent = count / total * 360
            if count == total:
                canvas.create_oval(
                    left,
                    top,
                    right,
                    bottom,
                    fill=color,
                    outline=COLORS["input"],
                    width=2,
                )
            else:
                canvas.create_arc(
                    left,
                    top,
                    right,
                    bottom,
                    start=angle,
                    extent=extent,
                    style=tk.PIESLICE,
                    fill=color,
                    outline=COLORS["input"],
                    width=2,
                )
            angle += extent

        legend_x = left + pie_size + 36
        legend_y = max(top + 14, 78)
        for label, color in categories:
            count = counts[label]
            percentage = count / total * 100 if total else 0
            canvas.create_oval(
                legend_x,
                legend_y,
                legend_x + 14,
                legend_y + 14,
                fill=color,
                outline="",
            )
            canvas.create_text(
                legend_x + 24,
                legend_y + 7,
                text=f"{label}: {count} ({percentage:.1f}%)",
                anchor="w",
                fill=COLORS["text"],
                font=("Segoe UI", 10),
            )
            legend_y += 34

        canvas.create_text(
            legend_x,
            legend_y + 4,
            text=f"{total} paragraph(s) analyzed",
            anchor="nw",
            fill=COLORS["muted"],
            font=("Segoe UI", 9),
        )

    def _draw_score_chart(self, chunks):
        canvas = self.detector_score_graph
        canvas.delete("all")
        canvas.update_idletasks()
        width = max(canvas.winfo_width(), 760)
        height = max(220, 92 + len(chunks) * 32)
        canvas.configure(scrollregion=(0, 0, width, height))
        canvas.create_text(
            14,
            12,
            text="LUKKINEN ENSEMBLE THRESHOLD SCORES",
            anchor="nw",
            fill=COLORS["text"],
            font=("Segoe UI", 11, "bold"),
        )
        canvas.create_text(
            14,
            33,
            text="0 = uncertain threshold · 1 = AI threshold · scores are not probabilities",
            anchor="nw",
            fill=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        left, right = 230, width - 70
        plot_top = 78
        plot_bottom = height - 12
        span = right - left
        min_score, max_score = -1.0, 2.0
        for threshold, color, label in (
            (0.0, COLORS["accent"], "Uncertain"),
            (1.0, COLORS["warning"], "AI"),
        ):
            x = left + (threshold - min_score) / (max_score - min_score) * span
            canvas.create_line(
                x,
                plot_top,
                x,
                plot_bottom,
                fill=color,
                dash=(3, 3),
            )
            canvas.create_text(
                x + 4,
                plot_top - 5,
                text=label,
                anchor="sw",
                fill=color,
                font=("Segoe UI", 8),
            )

        for index, chunk in enumerate(chunks):
            y = plot_top + 20 + index * 32
            canvas.create_text(
                14,
                y + 7,
                text=f"Paragraph {chunk['index']} · {chunk['label']}",
                anchor="w",
                fill=COLORS["text"],
                font=("Segoe UI", 9),
            )
            score = min(max_score, max(min_score, chunk["score"]))
            x = left + (score - min_score) / (max_score - min_score) * span
            zero_x = left + (0 - min_score) / (max_score - min_score) * span
            fill = (
                COLORS["warning"]
                if chunk["score"] >= 1.0
                else COLORS["accent"]
                if chunk["score"] >= 0.0
                else COLORS["success"]
            )
            canvas.create_rectangle(
                min(zero_x, x),
                y,
                max(zero_x, x),
                y + 14,
                fill=fill,
                outline="",
            )
            canvas.create_text(
                right + 5,
                y + 7,
                text=f"{chunk['score']:.2f}",
                anchor="w",
                fill=COLORS["muted"],
                font=("Segoe UI", 8),
            )

    def _show_cover_result(self, cover):
        window = tk.Toplevel(self.root)
        window.title("Generated Cover Text")
        window.geometry("720x480")
        window.configure(bg=COLORS["background"])
        window.columnconfigure(0, weight=1)
        window.rowconfigure(1, weight=1)

        ttk.Label(window, text="Cover Text Created", style="HeaderTitle.TLabel", padding=(16, 16, 16, 8)).grid(
            row=0, column=0, sticky="w"
        )
        frame, text_area = self._create_text_editor(window, height=12)
        frame.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 12))
        text_area.insert("1.0", cover)
        text_area.configure(state="disabled")

        ttk.Button(
            window,
            text="Copy Cover Text",
            style="Primary.TButton",
            command=lambda: self._copy_text(cover),
        ).grid(row=2, column=0, sticky="e", padx=16, pady=(0, 16))

    def _show_prompt_guide(self):
        window = tk.Toplevel(self.root)
        window.title("Context Passage Prompt Guide")
        window.geometry("560x360")
        window.resizable(False, False)
        window.configure(bg=COLORS["background"])
        window.transient(self.root)
        window.grab_set()

        ttk.Label(
            window,
            text="Build a natural context passage",
            style="HeaderTitle.TLabel",
            padding=(16, 16, 16, 8),
        ).pack(anchor="w")
        ttk.Label(
            window,
            text=(
                "Fill in the brackets with everyday details, then remove the brackets. "
                "Write 2–4 complete sentences; avoid leaving the placeholders in."
            ),
            style="Muted.TLabel",
            wraplength=520,
            padding=(16, 0, 16, 12),
        ).pack(anchor="w")

        template = (
            "Last [day or time], I [ordinary activity] at [place]. "
            "[Describe one or two specific details about what happened]. "
            "I felt [reaction], and afterward [what happened next]."
        )
        frame, text_area = self._create_text_editor(window, height=5)
        frame.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        text_area.insert("1.0", template)

        buttons = ttk.Frame(window)
        buttons.pack(fill="x", padx=16, pady=(0, 16))
        ttk.Button(
            buttons,
            text="Use This Template",
            style="Primary.TButton",
            command=lambda: self._use_prompt_template(
                text_area.get("1.0", "end-1c").strip() or template,
                window,
            ),
        ).pack(side="right")
        ttk.Button(
            buttons,
            text="Close",
            command=window.destroy,
        ).pack(side="right", padx=(0, 8))

    def _use_prompt_template(self, template, window):
        self.prompt_text.delete("1.0", "end")
        self.prompt_text.insert("1.0", template)
        self.prompt_text.focus_set()
        window.destroy()

    def _copy_decoded(self):
        msg = self.decoded_message.get("1.0", "end-1c")
        if msg:
            self._copy_text(msg)

    def _copy_text(self, text):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status.set("Copied content to system clipboard.")

    def _set_action_state(self, state):
        self.encode_button.configure(state=state)
        self.decode_button.configure(state=state)
        self.detector_analyze_button.configure(state=state)

    def _start_detector_analysis(self):
        text = self.detector_input.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showerror(
                "No text to analyze",
                "Paste some text before starting the analysis.",
                parent=self.root,
            )
            return
        try:
            detector._huggingface_paragraphs(text)
        except ValueError as error:
            messagebox.showerror(
                "Text does not meet model requirements",
                str(error),
                parent=self.root,
            )
            return
        if (
            not self.huggingface_download_confirmed
        ):
            if not messagebox.askyesno(
                "Download academic detector ensemble",
                "The first analysis downloads three model files totaling about "
                "2.2 GB if they are not already cached. An internet connection "
                "and sufficient disk space are required for that download. The "
                "text is analyzed locally and is not sent to a remote inference "
                "service.\n\nContinue?",
                parent=self.root,
            ):
                return
            self.huggingface_download_confirmed = True
        self._run_in_background(
            "detector_analyze",
            {"text": text},
        )


def main():
    root = tk.Tk()
    StegoApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()