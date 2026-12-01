using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("NoteLens")]
[assembly: AssemblyDescription("NoteLens - Sheet Music to MusicXML 4.0 Workbench")]
[assembly: AssemblyProduct("NoteLens")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
        string pythonw = Path.Combine(baseDir, "runtime", "python", "pythonw.exe");
        string python = Path.Combine(baseDir, "runtime", "python", "python.exe");
        string exe = File.Exists(pythonw) ? pythonw : (File.Exists(python) ? python : null);

        if (exe == null)
        {
            MessageBox.Show(
                "未找到内置 Python 运行环境（runtime\\python\\pythonw.exe）。\n请确认 NoteLens 便携包已完整解压，或先运行启动脚本配置环境。",
                "NoteLens",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return;
        }

        string launcher = Path.Combine(baseDir, "app", "desktop_launcher.py");
        if (!File.Exists(launcher))
        {
            MessageBox.Show(
                "未找到启动入口 app\\desktop_launcher.py，请确认目录完整。",
                "NoteLens",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return;
        }

        string extraArgs = "";
        if (args != null && args.Length > 0)
        {
            foreach (string a in args)
            {
                string escaped = a.Contains(" ") ? "\"" + a.Replace("\"", "\\\"") + "\"" : a;
                extraArgs += " " + escaped;
            }
        }

        var psi = new ProcessStartInfo
        {
            FileName = exe,
            Arguments = "-X utf8 \"" + launcher + "\"" + extraArgs,
            WorkingDirectory = baseDir,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        psi.EnvironmentVariables["PYTHONUTF8"] = "1";
        psi.EnvironmentVariables["NO_PROXY"] = "127.0.0.1,localhost";
        string vendorSrc = Path.Combine(baseDir, "vendor", "copisteria", "src");
        psi.EnvironmentVariables["PYTHONPATH"] = baseDir + ";" + vendorSrc;

        try
        {
            Process.Start(psi);
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                "启动 NoteLens 失败：\n" + ex.Message,
                "NoteLens",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
        }
    }
}
