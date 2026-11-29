use std::io;
use std::path::{Path, PathBuf};

pub(crate) fn base_stem(base: &Path) -> String {
    base.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string())
}

pub(crate) fn in_parent_of(base: &Path, name: String) -> PathBuf {
    match base.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(name),
        _ => PathBuf::from(name),
    }
}

pub(crate) fn numbered_path(
    base: &Path,
    tag: &str,
    marker: impl FnOnce(String) -> String,
    index_zero_based: usize,
    total: usize,
    ext: &str,
) -> PathBuf {
    if total <= 1 {
        return base.with_extension(ext);
    }
    let marker = marker(padded_index(index_zero_based, total));
    in_parent_of(base, format!("{}-{tag}-{marker}.{ext}", base_stem(base)))
}

fn padded_index(index_zero_based: usize, total: usize) -> String {
    let width = 3.max(total.to_string().len());
    format!("{:0width$}", index_zero_based + 1)
}

pub async fn write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        tokio::fs::create_dir_all(parent).await?;
    }
    tokio::fs::write(path, bytes).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_without_a_stem_is_named_output() {
        assert_eq!(base_stem(Path::new("..")), "output");
        assert_eq!(base_stem(Path::new("clips/take.mp4")), "take");
    }

    #[tokio::test]
    async fn write_bytes_creates_missing_parents_or_reports_why_it_could_not() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a/b/out.bin");
        write_bytes(&path, b"xyz").await.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"xyz");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let locked = dir.path().join("locked");
            std::fs::create_dir(&locked).unwrap();
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
            let error = write_bytes(&locked.join("new/out.bin"), b"x")
                .await
                .unwrap_err();
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(error.kind(), io::ErrorKind::PermissionDenied, "{error}");
        }
    }
}
