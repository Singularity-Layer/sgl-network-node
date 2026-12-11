//! `sgl login` lock. Moved out of node.rs unchanged (node.rs size rule, CLAUDE.md section 6).

use std::path::{Path, PathBuf};

/// A login in progress holds this lock (a file in the config dir). Before it existed, a second
/// `sgl login` overwrote the key file the first was about to register: the first login, approved in the
/// browser, then registered its own (older) key while the file held the newer one, and the node could
/// never sign anything the Grid accepted. A lock older than the device-auth session is a crash leftover.
pub(crate) const LOGIN_LOCK_STALE_SECS: u64 = 20 * 60;

pub(crate) struct LoginLock {
    path: PathBuf,
}

impl LoginLock {
    pub(crate) fn acquire(config_dir: &Path) -> Result<Self, String> {
        crate::crypto::create_secure_dir(config_dir)?;
        let path = config_dir.join("login.lock");
        for _ in 0..2 {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut file) => {
                    use std::io::Write;
                    let _ = writeln!(file, "{}", std::process::id());
                    return Ok(Self { path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let age = std::fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(u64::MAX);
                    if age > LOGIN_LOCK_STALE_SECS {
                        let _ = std::fs::remove_file(&path);
                        continue;
                    }
                    return Err(format!(
                        "Another login is already in progress (started {age}s ago). Finish it in your browser, or wait a few minutes for it to expire."
                    ));
                }
                Err(e) => return Err(format!("Couldn't start login: {e}")),
            }
        }
        Err("Couldn't take the login lock. Try again.".to_string())
    }
}

impl Drop for LoginLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("sgl-login-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_second_login_is_refused_while_the_first_is_waiting() {
        let dir = temp_dir("lock");
        let first = LoginLock::acquire(&dir).expect("first login takes the lock");
        let second = LoginLock::acquire(&dir);
        assert!(
            second.is_err(),
            "a second login must not run at the same time"
        );
        assert!(second.err().unwrap().contains("already in progress"));
        drop(first);
        assert!(
            LoginLock::acquire(&dir).is_ok(),
            "the lock is released when the login ends"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_crashed_logins_old_lock_does_not_block_forever() {
        let dir = temp_dir("stale");
        let lock_path = dir.join("login.lock");
        std::fs::write(&lock_path, "99999\n").unwrap();
        let old = std::time::SystemTime::now()
            - std::time::Duration::from_secs(LOGIN_LOCK_STALE_SECS + 60);
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&lock_path)
            .unwrap();
        file.set_modified(old).unwrap();
        assert!(
            LoginLock::acquire(&dir).is_ok(),
            "a lock older than the login session is a leftover"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
