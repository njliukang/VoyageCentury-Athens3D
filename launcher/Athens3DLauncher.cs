using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

namespace Athens3DLauncher
{
    internal static class Program
    {
        private static string QuoteArg(string arg)
        {
            if (string.IsNullOrEmpty(arg)) return "\"\"";
            if (arg.IndexOfAny(new[] { ' ', '\t', '"' }) < 0) return arg;
            return "\"" + arg.Replace("\"", "\\\"") + "\"";
        }

        private static string FindPythonw()
        {
            string[] candidates = new[]
            {
                @"D:\software\python\pythonw.exe",
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Programs\Python\Python312\pythonw.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Programs\Python\Python311\pythonw.exe"),
                @"C:\Python312\pythonw.exe",
                @"C:\Python311\pythonw.exe"
            };
            foreach (string path in candidates)
            {
                if (File.Exists(path)) return path;
            }

            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (string dir in pathEnv.Split(';'))
            {
                if (string.IsNullOrWhiteSpace(dir)) continue;
                try
                {
                    string candidate = Path.Combine(dir.Trim(), "pythonw.exe");
                    if (File.Exists(candidate)) return candidate;
                }
                catch { }
            }
            return null;
        }

        [STAThread]
        private static int Main(string[] args)
        {
            try
            {
                string baseDir = AppDomain.CurrentDomain.BaseDirectory;
                string mainPy = Path.Combine(baseDir, "main.py");
                if (!File.Exists(mainPy))
                {
                    MessageBox.Show(
                        "未找到主程序文件 main.py：\n" + mainPy,
                        "航海世纪 · 古典雅典 3D",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                string pythonw = FindPythonw();
                if (string.IsNullOrEmpty(pythonw))
                {
                    MessageBox.Show(
                        "未检测到 pythonw.exe 运行环境（需 Python 3.11+ 与 moderngl / glfw / numpy / Pillow）。",
                        "航海世纪 · 古典雅典 3D",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                var sb = new StringBuilder();
                sb.Append(QuoteArg(mainPy));
                bool waitForExit = false;
                if (args != null)
                {
                    foreach (string a in args)
                    {
                        sb.Append(' ').Append(QuoteArg(a));
                        if (a == "--capture-tour") waitForExit = true;
                    }
                }

                var psi = new ProcessStartInfo
                {
                    FileName = pythonw,
                    Arguments = sb.ToString(),
                    WorkingDirectory = baseDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WindowStyle = ProcessWindowStyle.Normal
                };

                Process proc = Process.Start(psi);
                if (proc == null)
                {
                    MessageBox.Show(
                        "无法启动原生 OpenGL 3D 引擎进程。",
                        "航海世纪 · 古典雅典 3D",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                if (waitForExit)
                {
                    proc.WaitForExit();
                    return proc.ExitCode;
                }
                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "启动失败：" + ex.Message,
                    "航海世纪 · 古典雅典 3D",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }
        }
    }
}
