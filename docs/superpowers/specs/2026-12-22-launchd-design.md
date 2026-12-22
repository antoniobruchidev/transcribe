# launchd service on macOS: design

**Intent.** `transcribe setup --service` works on a Mac as it does on Linux, so
an installer can run the same command on both. Before this, setup on a Mac wrote
a systemd unit and then failed because there is no `systemctl`.

**Goals.** On macOS, setup writes a LaunchAgent, (re)starts it and checks
`/healthz`. Plain `transcribe setup` offers the same file.

**Non-goals.** Apple GPU support, an uninstall command, starting before login,
log rotation. Linux behaviour does not change.

## Approaches

1. **LaunchAgent (chosen).** Per user, no admin rights, the counterpart of the
   systemd user unit. It starts at login, not at boot.
2. LaunchDaemon: starts at boot, but needs root and a user to run as.
3. `brew services`: adds Homebrew as a dependency and needs a formula.

## Design

- File: `~/Library/LaunchAgents/io.github.antoniobruchidev.transcribe.plist`,
  written with `plistlib`. An existing file that differs, or a symlink, is first
  saved as `.plist.bak` (then `.bak.1`, ...), by the code the unit already uses.
- Keys: `Label`; `ProgramArguments` (`<program> serve`); `RunAtLoad`;
  `KeepAlive` = `{SuccessfulExit: false}`, like `Restart=on-failure`;
  `ProcessType` = `Interactive`, so macOS does not throttle live transcription;
  `ExitTimeOut` = 10 seconds, so a service busy with a clip is gone before the
  15 seconds allowed for the restart end;
  `StandardOutPath` and `StandardErrorPath` = `~/Library/Logs/transcribe.log`;
  `EnvironmentVariables` with the same three folders the unit carries, if set.
- Start, in the `gui/<uid>` domain: `bootout` (fails when nothing is loaded;
  ignored), `enable`, `bootstrap`. `bootout` can return before the old service
  is gone, and `bootstrap` then fails, so `bootstrap` is retried once a second
  for up to 15 seconds.
- Then the existing `/healthz` check. Its hints name the log file, and the
  lingering advice is replaced by "It starts when you log in."
- `gui/<uid>` exists only while the user is logged in on the Mac's desktop. If
  `launchctl` fails, setup says so; the config and the model are already saved.

## Testing

Unit tests with a stubbed runner on Linux, for both platforms. Before merging:
one run on a real Mac (install, start, restart over a running service, crash
restart, and start after logging in again).
