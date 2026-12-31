import uvicorn

from revolut_x_trader.config import load_config
from revolut_x_trader.dashboard.app import create_app


def main() -> None:
    cfg = load_config()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.dashboard.host, port=cfg.dashboard.port)


if __name__ == "__main__":
    main()
