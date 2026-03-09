# CLAUDE.md — AI Assistant Guide for spectra-killer-ai

This file provides AI assistants with the context needed to work effectively in this codebase.

---

## Project Overview

**spectra-killer-ai** is a Python-based AI-driven algorithmic trading system targeting XAUUSD (Gold). It combines a CNN deep-learning model, a multi-model "Moon Dev Swarm Intelligence" consensus layer, and a comprehensive risk management framework. The system supports paper trading, live trading via MetaTrader 5, and backtesting.

- **Primary Language:** Python 3.10+
- **Build Tool:** setuptools (pyproject.toml)
- **Entry Point:** `spectra-killer` CLI (`src/spectra_killer_ai/interfaces/cli.py`)

---

## Repository Layout

```
src/spectra_killer_ai/       # Main package
├── core/                    # Trading engine, risk, portfolio, positions, event bus
├── strategies/
│   ├── technical/           # RSI, EMA, Bollinger Bands, session filtering
│   ├── ml/                  # CNN-based deep learning strategy (PyTorch)
│   └── advanced/            # Liquidity, volume profile, order flow, session analysis
├── data/sources/            # MT5 connector + XAUUSD market simulator
├── ml/training/             # Model trainer (PyTorch CNN) + data loader
├── integrations/            # Moon Dev Swarm (multi-model AI consensus)
├── interfaces/              # CLI (Typer + Rich), web dashboard (FastAPI + Plotly)
├── security/                # JWT auth, RBAC, credential manager, secure logging
└── utils/                   # Financial metrics, helpers, validation

tests/                       # pytest test suite
demo_scripts/                # Standalone integration / benchmark scripts
```

---

## Development Setup

### Install (editable)

```bash
pip install -e ".[dev]"
```

Optional extras:

```bash
pip install -e ".[trading]"    # MetaTrader5 + ta (technical analysis)
pip install -e ".[ml]"         # torch, torchvision, scikit-learn, optuna
pip install -e ".[dashboard]"  # FastAPI, uvicorn, plotly, websockets
pip install -e ".[all]"        # All optional extras
```

### Environment Variables

There is no `.env.example` file. The following variables are used at runtime and must be set manually:

| Variable | Purpose |
|---|---|
| `MT5_LOGIN` | MetaTrader 5 account login |
| `MT5_PASSWORD` | MetaTrader 5 account password |
| `MT5_SERVER` | MetaTrader 5 broker server |
| `DATABASE_URL` | Database connection string |
| `OPENAI_API_KEY` | OpenAI integration (Moon Dev Swarm) |

Sensitive values are loaded via `python-dotenv` and retrieved safely with `secure_get_env()` from `src/spectra_killer_ai/security/credential_manager.py`.

---

## Running the System

```bash
spectra-killer quick                            # Quick market analysis
spectra-killer paper-trade [--symbol XAUUSD] [--duration 60] [--config path]
spectra-killer backtest [--days 730] [--revenue-detailed]
spectra-killer dashboard [--port 8080]
spectra-killer config [--show] [--validate]
spectra-killer status
```

Demo/integration scripts in `demo_scripts/` can be run directly with `python demo_scripts/<name>.py`.

---

## Testing

```bash
pytest                            # Run all tests
pytest -m unit                    # Unit tests only
pytest -m integration             # Integration tests only
pytest -m slow                    # Slow tests only
pytest --cov=spectra_killer_ai    # With coverage report
```

Test files live in `tests/`. Demo-style benchmark scripts live in `demo_scripts/` and are not part of the pytest suite.

**Markers defined in `pyproject.toml`:**
- `slow` — long-running tests
- `integration` — requires external services or ML models
- `unit` — pure unit tests

---

## Code Quality

All three tools are configured in `pyproject.toml`:

```bash
black src/ tests/          # Format (88-char line length, Python 3.10+)
ruff check src/ tests/     # Lint (rules: E, F, I, N, UP, B, A, C4, DTZ, T10)
mypy src/                  # Type check (strict mode)
```

Rules to be aware of:
- `E501` (line too long) and `N806` (variable name in function should be lowercase) are ignored by ruff.
- MyPy is strict — all public functions and methods must have full type annotations.

---

## Architecture & Key Conventions

### Event-Driven Design

All cross-component communication goes through `EventBus` (`core/events.py`). Subscribe and emit events using `EventType` enum values rather than direct method calls between modules. The shared bus instance is a module-level singleton.

### Async-First

The engine and most I/O operations are async (`asyncio`). New trading-path code should be `async def` and awaited properly. Avoid blocking calls inside async contexts.

### Financial Precision

All monetary values and P&L calculations use `decimal.Decimal`, not `float`, to avoid floating-point drift.

### Type Annotations Required

MyPy runs in strict mode. Every function signature (including return types) must be annotated. Use `dataclass` for structured data, `Enum` for fixed sets of values.

### Structured Logging

Use `structlog` for all logging. Each module creates its own logger:

```python
import structlog
log = structlog.get_logger(__name__)
```

Never use `print()` for runtime diagnostics.

### Security Patterns

- Do **not** log secrets, API keys, or credentials; the secure logging layer in `security/secure_logging.py` redacts sensitive fields automatically.
- Retrieve environment variables with `secure_get_env()` instead of `os.getenv()` directly.
- Authentication is JWT-based with RBAC roles: `Admin`, `Trader`, `Viewer`, `API_Client`.

### Module Separation

| Layer | Package | Responsibility |
|---|---|---|
| Core engine | `core/` | Orchestration, risk, portfolio, positions, events |
| Strategies | `strategies/` | Signal generation (technical, ML, advanced) |
| Data | `data/` | Market data ingestion (live MT5 or simulated) |
| ML | `ml/` | Model training, data loading |
| Integrations | `integrations/` | External AI models (Moon Dev Swarm) |
| Interfaces | `interfaces/` | CLI and web dashboard |
| Security | `security/` | Auth, credentials, validation, logging |
| Utils | `utils/` | Shared helpers and financial metrics |

Do not create cross-layer imports that bypass this hierarchy (e.g., `strategies/` importing from `interfaces/`).

### Data Format

Market data is always OHLCV in `pandas.DataFrame` format with a `DatetimeIndex`. NumPy arrays are used for ML model inputs after normalization.

### Configuration

The system is configured via YAML files. CLI flags can override config values. Keep all tunable parameters in configuration rather than hard-coding them in source files.

---

## Key Files Reference

| File | Description |
|---|---|
| `src/spectra_killer_ai/core/engine.py` | `SpectraTradingEngine` — main orchestrator |
| `src/spectra_killer_ai/core/risk_manager.py` | `RiskManager`, `RiskLevel`, `RiskMetrics` |
| `src/spectra_killer_ai/core/portfolio.py` | `Portfolio` — position tracking + analytics |
| `src/spectra_killer_ai/core/position.py` | `Position` — individual trade lifecycle |
| `src/spectra_killer_ai/core/events.py` | `EventBus`, `EventType` |
| `src/spectra_killer_ai/strategies/ml/cnn_trader.py` | CNN deep learning strategy (PyTorch) |
| `src/spectra_killer_ai/integrations/moon_dev.py` | Multi-model AI swarm consensus |
| `src/spectra_killer_ai/data/sources/simulator.py` | XAUUSD market data simulator |
| `src/spectra_killer_ai/data/sources/mt5_connector.py` | MetaTrader 5 live data connector |
| `src/spectra_killer_ai/security/auth.py` | JWT auth + RBAC |
| `src/spectra_killer_ai/interfaces/cli.py` | Typer CLI entry point |
| `pyproject.toml` | Packaging, dependencies, tool config |
| `pytest.ini` | pytest discovery configuration |

---

## Important Warnings

- **No CI/CD is configured.** There are no GitHub Actions workflows. Run quality checks and tests locally before pushing.
- **Trading disclaimer:** This system executes real financial trades when connected to a live MT5 account. Never run `paper-trade` or `backtest` flags against a live account unintentionally.
- **ML models:** The CNN model file must be present at the configured path; the system falls back to a dummy model if not found, which produces random signals. Ensure a trained model is in place before live trading.
