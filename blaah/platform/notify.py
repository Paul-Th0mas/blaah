"""Cross-platform desktop notifications (macOS Notification Center and Windows Toast)."""

from __future__ import annotations

import subprocess
import sys
import xml.sax.saxutils as xml_utils

# Registered built-in PowerShell AUMID so Windows 10/11 displays toast notifications reliably.
_WINDOWS_POWERSHELL_AUMID = (
    r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
)


def notify(title: str, message: str, sound: str = "Glass") -> None:
    """Display a desktop notification; never raises on failure."""
    try:
        if sys.platform == "darwin":
            script = (
                f'display notification "{_osa_esc(message)}" '
                f'with title "{_osa_esc(title)}" sound name "{_osa_esc(sound)}"'
            )
            subprocess.Popen(["osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif sys.platform == "win32":
            ps = _windows_toast_script(title, message)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", ps],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
    except OSError:
        pass


def _osa_esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _windows_toast_script(title: str, message: str) -> str:
    t = xml_utils.escape(title).replace("'", "''")
    m = xml_utils.escape(message).replace("'", "''")
    aumid = _WINDOWS_POWERSHELL_AUMID.replace("'", "''")
    return (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null; "
        "$xml = New-Object Windows.Data.Xml.Dom.XmlDocument; "
        f"$xml.LoadXml('<toast><visual><binding template=\"ToastText02\"><text id=\"1\">{t}</text><text id=\"2\">{m}</text></binding></visual></toast>'); "
        "$toast = [Windows.UI.Notifications.ToastNotification]::new($xml); "
        f"[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{aumid}').Show($toast)"
    )
