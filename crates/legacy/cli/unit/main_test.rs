use super::*;

fn server_limits(args: &[&str]) -> Result<server::SessionLimits> {
    let cli = Cli::try_parse_from(["cli", "server", "--model", "local"].into_iter().chain(args.iter().copied()))?;
    let Some(Commands::Server {
        sessions,
        ..
    }) = cli.command
    else {
        panic!("expected server command")
    };
    sessions.limits()
}

#[test]
fn server_limits_use_defaults_or_the_supplied_values() {
    let defaults = server_limits(&[]).unwrap();
    assert_eq!((defaults.max_cached, defaults.max_active), (2, 1));
    let custom = server_limits(&["--max-cached-sessions", "4", "--max-active-requests", "3"]).unwrap();
    assert_eq!((custom.max_cached, custom.max_active), (4, 3));
}

#[test]
fn server_limits_require_positive_numbers() {
    for flag in ["--max-cached-sessions", "--max-active-requests"] {
        for value in ["0", "-1"] {
            assert!(Cli::try_parse_from(["cli", "server", "--model", "local", flag, value]).is_err());
        }
    }
}

#[test]
fn active_limit_cannot_exceed_session_capacity() {
    let error = server_limits(&["--max-active-requests", "3"]).unwrap_err();
    assert!(error.to_string().contains("--max-active-requests cannot exceed --max-cached-sessions"));
}
