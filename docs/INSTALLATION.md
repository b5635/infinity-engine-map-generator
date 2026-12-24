# Installing

1. Put the folder where you want it. It needs a few GB for Python packages and 9 GB or more for a model.
2. Double-click `Start.bat`.

The first start looks for Python 3.10 or newer, and gets its own copy if there is none. Then it installs the packages into `.venv` inside the folder. You don't need admin rights, and nothing outside the folder changes except your settings.

## The other batch files

| File | When to use it |
|---|---|
| `Start.bat` | Always |
| `Start.bat --debug` | It doesn't start and you want to see why |
| `launch.bat` | The same with a visible window |
| `setup.bat` | Something is broken. Installs all packages again and leaves your models and maps alone |

## Where things are

| What | Where |
|---|---|
| Models and styles | `models` |
| Your maps | `output` |
| Training sets and test pictures | `training` |
| Logs | `logs` |
| Settings, history, your own ideas | `%APPDATA%\InfinityEngineMapGenerator` |

Change the model folder on the Models tab and the maps folder under File. The app writes both to a file called `.env` in the main folder. You can edit it by hand:

```ini
IMMG_MODEL_DIR=D:\AI\models
IMMG_OUTPUT_DIR=D:\maps
```

Once a model is downloaded the app works offline.

## Removing it

Delete the folder, and `%APPDATA%\InfinityEngineMapGenerator` if you want the settings gone too.
