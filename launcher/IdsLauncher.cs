using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

internal static class Program
{
    [STAThread]
    private static void Main()
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        string project = AppDomain.CurrentDomain.BaseDirectory;
        if (!File.Exists(Path.Combine(project, "run_ids.py")) ||
            !File.Exists(Path.Combine(project, "launcher", "run_logged.py")))
        {
            MessageBox.Show("Откройте IDS.exe из папки проекта, где находится run_ids.py.",
                            "IDS", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return;
        }
        Application.Run(new LauncherForm(project));
    }
}

internal sealed class LauncherForm : Form
{
    private sealed class Adapter
    {
        internal string Number;
        internal string Device;
        internal string Name;

        public override string ToString()
        {
            return Number + ". " + Name;
        }
    }

    private readonly string project;
    private readonly TextBox input = new TextBox { ReadOnly = true, Dock = DockStyle.Fill };
    private readonly ComboBox adapters = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Dock = DockStyle.Fill };
    private readonly NumericUpDown duration = new NumericUpDown { Minimum = 1, Maximum = int.MaxValue, Value = 120, Width = 70 };
    private readonly Button browse = ButtonFor("Выбрать файл…");
    private readonly Button check = ButtonFor("Проверить");
    private readonly Button refresh = ButtonFor("Обновить");
    private readonly Button capture = ButtonFor("Начать захват");
    private readonly Button dashboard = ButtonFor("Открыть веб-панель");
    private readonly Button folder = ButtonFor("Папка прогона");
    private readonly TextBox log = new TextBox
    {
        Dock = DockStyle.Fill, Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Vertical
    };
    private readonly Label status = new Label { AutoSize = true, Text = "Выберите запись или сетевой интерфейс." };
    private readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 200 };
    private Process job;
    private string resultDirectory;
    private string jobLog;
    private StreamReader reader;
    private bool liveJob;
    private bool loadingAdapters;
    private bool preparingLive;
    private Process panel;
    private Uri panelAddress;

    internal LauncherForm(string project)
    {
        this.project = project;
        Text = "IDS — анализ сетевого трафика";
        Font = new Font("Segoe UI", 10);
        ClientSize = new Size(770, 480);
        MinimumSize = new Size(715, 430);
        StartPosition = FormStartPosition.CenterScreen;
        input.AccessibleName = "Путь к записи";
        adapters.AccessibleName = "Сетевой интерфейс";
        duration.AccessibleName = "Лимит захвата в секундах";
        log.AccessibleName = "Журнал IDS";
        log.Font = new Font("Consolas", 10);
        log.BackColor = SystemColors.Window;

        var layout = new TableLayoutPanel { Dock = DockStyle.Fill, Padding = new Padding(14), ColumnCount = 1, RowCount = 5 };
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 72));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 72));
        layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        Controls.Add(layout);

        layout.Controls.Add(Section("Проверка записи PCAP или PCAPNG", input, browse, check), 0, 0);
        var seconds = new Label { Text = "Лимит, с", AutoSize = true, Anchor = AnchorStyles.Left };
        layout.Controls.Add(Section("Живой захват", adapters, refresh, seconds, duration, capture), 0, 1);
        var tools = new FlowLayoutPanel { AutoSize = true, Dock = DockStyle.Fill, WrapContents = false };
        tools.Controls.Add(dashboard);
        tools.Controls.Add(folder);
        layout.Controls.Add(tools, 0, 2);
        var journal = new GroupBox { Text = "Журнал", Dock = DockStyle.Fill, Padding = new Padding(8) };
        journal.Controls.Add(log);
        layout.Controls.Add(journal, 0, 3);
        layout.Controls.Add(status, 0, 4);

        browse.Click += delegate { ChooseFile(); };
        check.Click += delegate { StartRun(false, null); };
        refresh.Click += async delegate { await RefreshAdapters(); };
        capture.Click += async delegate { await StartCapture(); };
        dashboard.Click += async delegate { await OpenDashboard(); };
        folder.Click += delegate { OpenTarget(resultDirectory); };
        adapters.SelectedIndexChanged += delegate { UpdateButtons(); };
        Shown += async delegate { await RefreshAdapters(); };
        timer.Tick += delegate { PollRun(); };
        timer.Start();
        UpdateButtons();
    }

    private static Button ButtonFor(string text)
    {
        return new Button { Text = text, AutoSize = true, Padding = new Padding(8, 2, 8, 2), Anchor = AnchorStyles.Left };
    }

    private static GroupBox Section(string name, params Control[] children)
    {
        var group = new GroupBox { Text = name, Dock = DockStyle.Fill, Padding = new Padding(8) };
        var row = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = children.Length, RowCount = 1 };
        row.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        for (int i = 1; i < children.Length; i++)
            row.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        row.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        children[0].Dock = DockStyle.None;
        children[0].Anchor = AnchorStyles.Left | AnchorStyles.Right;
        for (int i = 0; i < children.Length; i++)
            row.Controls.Add(children[i], i, 0);
        group.Controls.Add(row);
        return group;
    }

    private string TrainingPython()
    {
        string local = Path.Combine(project, ".venv", "Scripts", "python.exe");
        string desktop = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
                                      "IDS_ML", ".venv", "Scripts", "python.exe");
        string installed = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                                        "Desktop", "IDS_ML", ".venv", "Scripts", "python.exe");
        foreach (string candidate in new[] { local, desktop, installed })
            if (File.Exists(candidate))
                return candidate;
        throw new FileNotFoundException("Не найден Python для IDS. Проверьте .venv проекта или IDS_ML\\.venv на рабочем столе.");
    }

    private void ChooseFile()
    {
        using (var dialog = new OpenFileDialog())
        {
            dialog.Title = "Выберите запись трафика";
            dialog.Filter = "Записи трафика (*.pcap;*.pcapng)|*.pcap;*.pcapng";
            dialog.CheckFileExists = true;
            dialog.RestoreDirectory = true;
            string examples = Path.Combine(project, "runs", "ids_iot_protocols");
            dialog.InitialDirectory = Directory.Exists(examples) ? examples : project;
            if (dialog.ShowDialog(this) == DialogResult.OK)
                input.Text = dialog.FileName;
        }
        UpdateButtons();
    }

    private static async Task<List<Adapter>> ReadAdapters()
    {
        string dumpcap = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Wireshark", "dumpcap.exe");
        if (!File.Exists(dumpcap))
            throw new FileNotFoundException("В папке Wireshark не найден dumpcap.exe.");
        var start = Headless(dumpcap, "-D");
        start.RedirectStandardOutput = true;
        start.RedirectStandardError = true;
        start.StandardOutputEncoding = Encoding.UTF8;
        start.StandardErrorEncoding = Encoding.UTF8;
        using (var process = Process.Start(start))
        {
            Task<string> output = process.StandardOutput.ReadToEndAsync();
            Task<string> error = process.StandardError.ReadToEndAsync();
            if (!await Task.Run(() => process.WaitForExit(8000)))
            {
                process.Kill();
                throw new TimeoutException("Wireshark не вернул список сетевых интерфейсов.");
            }
            if (process.ExitCode != 0)
                throw new InvalidOperationException("Не удалось получить список интерфейсов. " + (await error).Trim());

            var found = new List<Adapter>();
            foreach (string line in (await output).Split('\n'))
            {
                Match match = Regex.Match(line.Trim(), @"^(\d+)\.\s+(\S+)(?:\s+\((.*)\))?$");
                if (match.Success)
                    found.Add(new Adapter { Number = match.Groups[1].Value, Device = match.Groups[2].Value,
                                            Name = match.Groups[3].Success ? match.Groups[3].Value : match.Groups[2].Value });
            }
            return found;
        }
    }

    private async Task RefreshAdapters()
    {
        loadingAdapters = true;
        UpdateButtons();
        var selected = adapters.SelectedItem as Adapter;
        try
        {
            List<Adapter> found = await ReadAdapters();
            if (IsDisposed)
                return;
            adapters.Items.Clear();
            foreach (Adapter adapter in found)
            {
                adapters.Items.Add(adapter);
                if (selected != null && adapter.Device == selected.Device)
                    adapters.SelectedItem = adapter;
            }
            if (found.Count == 0)
                WriteLog("Доступных сетевых интерфейсов нет.");
        }
        catch (Exception error)
        {
            if (!IsDisposed)
                WriteLog(error.Message);
        }
        finally
        {
            loadingAdapters = false;
            if (!IsDisposed)
                UpdateButtons();
        }
    }

    private async Task StartCapture()
    {
        var selected = adapters.SelectedItem as Adapter;
        if (selected == null)
            return;
        preparingLive = true;
        UpdateButtons();
        try
        {
            Adapter current = (await ReadAdapters()).Find(adapter => adapter.Device == selected.Device);
            if (IsDisposed)
                return;
            if (current == null)
                throw new InvalidOperationException("Выбранный интерфейс больше недоступен. Обновите список.");
            StartRun(true, current.Number);
        }
        catch (Exception error)
        {
            if (!IsDisposed)
                ShowError(error.Message);
        }
        finally
        {
            preparingLive = false;
            if (!IsDisposed)
                UpdateButtons();
        }
    }

    private void StartRun(bool live, string interfaceNumber)
    {
        try
        {
            if (!live && !File.Exists(input.Text))
                throw new FileNotFoundException("Выберите существующую запись PCAP или PCAPNG.");
            string python = TrainingPython();
            string id = RunId(live ? "ids_exe_live" : "ids_exe_pcap");
            string output = Path.Combine(project, "runs", id);
            string trace = LogPath(id);
            string[] arguments = live
                ? new[] { "--interface", interfaceNumber, "--output", output, "--duration-seconds",
                          duration.Value.ToString(CultureInfo.InvariantCulture), "--measure" }
                : new[] { "--input", input.Text, "--output", output };
            job = StartLogged(python, live ? "run_live_ids.py" : "run_ids.py", trace, arguments);
            jobLog = trace;
            liveJob = live;
            resultDirectory = output;
            log.Clear();
            WriteLog("Папка прогона " + output);
            status.Text = live ? "Живой захват выполняется…" : "Запись обрабатывается…";
            UpdateButtons();
        }
        catch (Exception error)
        {
            ShowError(error.Message);
        }
    }

    private void PollRun()
    {
        if (job == null)
            return;
        bool finished = job.HasExited;
        try
        {
            if (reader == null && File.Exists(jobLog))
                reader = new StreamReader(new FileStream(jobLog, FileMode.Open, FileAccess.Read, FileShare.ReadWrite), Encoding.UTF8);
            if (reader != null)
                log.AppendText(reader.ReadToEnd().Replace("\r\n", "\n").Replace("\n", Environment.NewLine));
        }
        catch (IOException)
        {
            // Повторяем чтение после завершения записи рабочим процессом.
        }
        UpdateButtons();
        if (!finished)
            return;
        int exitCode = job.ExitCode;
        job.Dispose();
        job = null;
        if (reader != null)
        {
            reader.Dispose();
            reader = null;
        }
        try
        {
            if (exitCode != 0)
                throw new InvalidOperationException("Обработка прервана. Код " + exitCode + ". Журнал " + jobLog);
            string report = Path.Combine(resultDirectory, liveJob ? "live_report.json" : "coverage.json");
            var data = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(File.ReadAllText(report));
            if (!File.Exists(Path.Combine(resultDirectory, "alerts.csv")))
                throw new IOException("В папке прогона отсутствует alerts.csv.");
            status.Text = String.Format("Готово. Оценено потоков {0:N0}. Тревог {1:N0}.",
                                        data["flows_classified"], data["alerts"]);
        }
        catch (Exception error)
        {
            status.Text = "Ошибка прогона";
            WriteLog(error.Message);
        }
        UpdateButtons();
    }

    private async Task OpenDashboard()
    {
        dashboard.Enabled = false;
        try
        {
            Uri address = await EnsureDashboard();
            if (!IsDisposed)
            {
                WriteLog("Веб-панель " + address);
                OpenTarget(address.AbsoluteUri);
            }
        }
        catch (Exception error)
        {
            StopPanel();
            if (!IsDisposed)
                ShowError(error.Message);
        }
        finally
        {
            if (!IsDisposed)
                dashboard.Enabled = true;
        }
    }

    private async Task<Uri> EnsureDashboard()
    {
        if (panel != null && !panel.HasExited)
            return panelAddress;
        StopPanel();
        string python = Path.Combine(project, ".venv-dashboard", "Scripts", "python.exe");
        if (!File.Exists(python))
            python = TrainingPython();
        var socket = new TcpListener(IPAddress.Loopback, 0);
        socket.Start();
        int port = ((IPEndPoint)socket.LocalEndpoint).Port;
        socket.Stop();
        Uri address = new Uri("http://127.0.0.1:" + port + "/");
        string trace = LogPath(RunId("ids_exe_panel"));
        panel = StartLogged(python, "ids_dashboard.py", trace, "--port", port.ToString(CultureInfo.InvariantCulture),
                            "--runs-dir", Path.Combine(project, "runs"));
        if (!await Task.Run(() => WaitForPanel(address)))
            throw new TimeoutException("Веб-панель не ответила. Журнал " + trace);
        panelAddress = address;
        return address;
    }

    private static bool WaitForPanel(Uri address)
    {
        var watch = Stopwatch.StartNew();
        while (watch.Elapsed < TimeSpan.FromSeconds(10))
        {
            try
            {
                var request = WebRequest.CreateHttp(new Uri(address, "/api/runs"));
                request.Proxy = null;
                request.Timeout = 500;
                using (var response = (HttpWebResponse)request.GetResponse())
                    return response.StatusCode == HttpStatusCode.OK;
            }
            catch (WebException)
            {
                Thread.Sleep(150);
            }
        }
        return false;
    }

    private void StopPanel()
    {
        if (panel == null)
            return;
        try
        {
            if (!panel.HasExited)
                panel.Kill();
        }
        catch (InvalidOperationException)
        {
            // Запущенный лаунчером сервер может завершиться между вызовами HasExited и Kill.
        }
        finally
        {
            panel.Dispose();
            panel = null;
        }
    }

    private void OpenTarget(string target)
    {
        try
        {
            Process.Start(new ProcessStartInfo(target) { UseShellExecute = true });
        }
        catch (Exception error)
        {
            ShowError("Не удалось открыть " + target + Environment.NewLine + error.Message);
        }
    }

    private Process StartLogged(string executable, string script, string trace, params string[] arguments)
    {
        var all = new List<string> { "-B", "-X", "utf8", Path.Combine(project, "launcher", "run_logged.py"),
                                     trace, Path.Combine(project, script) };
        all.AddRange(arguments);
        var start = Headless(executable, String.Join(" ", all.ConvertAll(QuoteArgument)));
        start.WorkingDirectory = project;
        return Process.Start(start);
    }

    private static ProcessStartInfo Headless(string executable, string arguments)
    {
        return new ProcessStartInfo(executable, arguments) { CreateNoWindow = true, UseShellExecute = false };
    }

    private static string QuoteArgument(string value)
    {
        var quoted = new StringBuilder("\"");
        int backslashes = 0;
        foreach (char character in value)
        {
            if (character == '\\')
            {
                backslashes++;
                continue;
            }
            quoted.Append('\\', character == '"' ? backslashes * 2 + 1 : backslashes).Append(character);
            backslashes = 0;
        }
        return quoted.Append('\\', backslashes * 2).Append('"').ToString();
    }

    private string LogPath(string id)
    {
        string logs = Directory.CreateDirectory(Path.Combine(project, "logs")).FullName;
        return Path.Combine(logs, id + ".log");
    }

    private static string RunId(string prefix)
    {
        return prefix + "_" + DateTime.Now.ToString("yyyyMMdd_HHmmss_fff", CultureInfo.InvariantCulture)
            + "_" + Guid.NewGuid().ToString("N").Substring(0, 6);
    }

    private void UpdateButtons()
    {
        bool available = job == null && !preparingLive;
        browse.Enabled = available;
        check.Enabled = available && input.Text.Length > 0;
        adapters.Enabled = available && !loadingAdapters;
        refresh.Enabled = available && !loadingAdapters;
        duration.Enabled = available;
        capture.Enabled = available && !loadingAdapters && adapters.SelectedItem != null;
        folder.Enabled = resultDirectory != null && Directory.Exists(resultDirectory);
    }

    private void WriteLog(string line)
    {
        log.AppendText(line + Environment.NewLine);
    }

    private void ShowError(string message)
    {
        WriteLog(message);
        MessageBox.Show(this, message, "IDS", MessageBoxButtons.OK, MessageBoxIcon.Error);
    }

    protected override void OnFormClosed(FormClosedEventArgs e)
    {
        timer.Dispose();
        if (reader != null)
            reader.Dispose();
        if (job != null)
            job.Dispose();
        StopPanel();
        base.OnFormClosed(e);
    }
}
