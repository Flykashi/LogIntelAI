# Runbook: Disk Storage Exhaustion

## Symptoms
- "Disk /var usage at 96% on db-02", "No space left on device", "Inode usage 99% on volume /data", "Failed to write to disk: input/output error".
- Databases refuse writes, logs stop rotating, applications crash on write.

## Likely causes
- Unrotated or verbose logs, core dumps and temporary files.
- Database growth, large transaction logs, or backups stored on the same volume.
- Inode exhaustion from millions of small files.
- A failing disk reporting I/O errors.

## Diagnosis steps
- Find the largest directories and the fastest-growing files.
- Check inode usage separately from block usage.
- Check log rotation and backup schedules.
- Check disk health messages and kernel I/O errors.

## Remediation steps
- Free space safely: compress or remove old logs and temporary files (deleting data requires approval).
- Expand the volume or move data and backups to separate storage.
- Fix log rotation and set retention limits.
- Replace the disk if hardware errors are reported and restore from backup if data is damaged.

## Verification
- Free space stays above 20 percent and inode use below 80 percent.
- Writes succeed and no I/O errors appear in the logs.
