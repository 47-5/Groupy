# Groupy Windows 打包指南 / Windows build guide

[中文用户手册](USER_MANUAL_zh.md) · [English user manual](USER_MANUAL_en.md) · [Release checklist](../RELEASE_CHECKLIST.md) · [Package size report](../PACKAGING_SIZE_REPORT.md)

仅供维护者。运行桌面版只需完整解压后双击 `Groupy.exe`。以下命令从包含 `pyproject.toml` 的项目根目录执行。

For maintainers. Desktop users only need to extract the whole archive and double-click `Groupy.exe`. Run these commands from the project root containing `pyproject.toml`.

## 1. 打包环境 / Build environment

建议单独建立只含 GUI 所需依赖的环境。指定 OpenBLAS 是为减少打包体积，MG 本身不要求 MKL。`--no-deps` 仅适用于已安装所列依赖的环境。

Use a dedicated GUI environment. OpenBLAS helps reduce distribution size; MG does not require MKL. Use `--no-deps` only after installing the dependencies below.

```powershell
conda create -n groupy_package -c conda-forge python=3.11 rdkit pandas numpy openpyxl tqdm joblib pyside6 pyinstaller "libblas=*=*openblas"
conda activate groupy_package
python -m pip install -e . --no-deps
Groupy-GUI --check
python scripts\build_windows_app.py --dry-run
```

若使用其他已配好 RDKit 的 Python 环境，可用 `python -m pip install -e ".[gui,package]"` 补齐打包依赖。

In another Python environment with RDKit already set up, `python -m pip install -e ".[gui,package]"` installs GUI and packaging dependencies.

## 2. 构建 / Build

**先备份旧包。** 默认构建会清理同名输出目录。`--no-clean-dist` 只跳过脚本的预清理，PyInstaller 仍可能覆盖文件。要保留旧构建，请指定新的 `--dist-path`。`--dry-run` 只打印命令，不生成应用。

**Back up previous packages first.** The default build cleans the existing output of the same name. `--no-clean-dist` skips the script's cleanup, but PyInstaller may still overwrite files. Choose a fresh `--dist-path` to preserve an earlier build. `--dry-run` prints the command without building.

```powershell
python scripts\build_windows_app.py
```

默认输出为 `dist\Groupy\Groupy.exe`。发布整个 `dist\Groupy` 目录，不能只取 EXE 或手动删减 `_internal`。可选 `--mode onefile` 生成 `dist\Groupy.exe`，需要单独验证。

The default executable is `dist\Groupy\Groupy.exe`. Distribute the complete `dist\Groupy` folder. Do not send the EXE alone or prune `_internal` manually. The optional `--mode onefile` produces `dist\Groupy.exe` and needs separate testing.

## 3. 调试与交付 / Debugging and handoff

默认采用无控制台模式。需要看启动错误时，可另建调试版，不要覆盖发布包。

The default build is windowed. To see startup errors, use a separate console build.

```powershell
python scripts\build_windows_app.py --console --name GroupyDebug --dist-path dist-debug --work-path build\debug-work --spec-path build\debug-spec
.\dist-debug\GroupyDebug\GroupyDebug.exe
```

打包脚本不会自动附带 Markdown 手册。如果要随包交付文档，请在发行压缩包内保留 `manual/` 下手册、`images/` 和 `samples/` 的相对路径；指向仓库其余位置的技术资料需要另附或提供对应版本的仓库链接。在无开发环境的 Windows 机器上解压，逐项测试启动、[乙醇计算](USER_MANUAL_zh.md#start)、[基团高亮](USER_MANUAL_zh.md#groups)、[批量导出及错误行](USER_MANUAL_zh.md#examples)，并检查图片与示例能否打开。

The script does not bundle the Markdown manuals. To include them in the archive, preserve the relative layout of the manuals, `images/` and `samples/` inside `manual/`. Include other referenced documents separately or provide the matching repository link. Extract on Windows without a development environment and check startup, [ethanol prediction](USER_MANUAL_en.md#start), [group highlights](USER_MANUAL_en.md#groups), [batch and error exports](USER_MANUAL_en.md#examples), images and sample files.
