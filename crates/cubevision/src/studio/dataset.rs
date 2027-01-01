//! Assemble a clean, self-contained selection outside the draft. A changed
//! selection withdraws the old snapshot, including files no longer selected.
use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

fn unique(dir: &Path, kind: &str) -> PathBuf {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    dir.join(format!(".{kind}-{now}"))
}

pub(super) fn destination(dir: &Path) -> PathBuf {
    if let Some(parent) = dir.parent()
        && parent.ends_with("cubevision-studio")
        && let Some(id) = dir.file_name()
        && id.to_string_lossy().starts_with("take-")
    {
        return parent.join("final").join(id);
    }
    dir.join("final")
}

pub(super) fn withdraw(dir: &Path) -> Result<Option<PathBuf>> {
    let target = destination(dir);
    if !target.try_exists()? {
        return Ok(None);
    }
    let mut lines = BufReader::new(fs::File::open(target.join("reviewed.jsonl"))?).lines();
    let header: Value = serde_json::from_str(&lines.next().context("Missing dataset header")??)?;
    ensure!(header["schema"] == "cubevision.temporal.v1" && header["selection"] == "explicit", "Unrecognized final directory");
    // Windows cannot rename the directory while its manifest is still open.
    drop(lines);
    let backup = unique(dir, "previous");
    fs::rename(&target, &backup).context("Close the old export so it can be withdrawn")?;
    Ok(Some(backup))
}

pub(super) fn publish(take: &Take, dir: &Path) -> Result<PathBuf> {
    let target = destination(dir);
    let temp = unique(dir, "building");
    fs::create_dir(&temp)?;
    let result = (|| -> Result<PathBuf> {
        fs::create_dir(temp.join("images"))?;
        take.write_labels(dir, &temp)?;
        fs::create_dir_all(target.parent().context("Missing destination")?)?;
        let old = withdraw(dir)?;
        if let Err(e) = fs::rename(&temp, &target) {
            if let Some(path) = old {
                fs::rename(path, &target)?;
            }
            return Err(e.into());
        }
        Ok(target.join("reviewed.jsonl"))
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&temp);
    }
    result
}
