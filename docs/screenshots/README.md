# Required screenshots

| File | Shows | When to take it |
|---|---|---|
| `raw_data_listing.png` | `aws s3 ls --human-readable --summarize --recursive s3://<our-bucket>/<raw-prefix>/` on the raw input, with the total size (at least 50 GB) at the bottom. Add `--no-sign-request` only for a public bucket. | After the copy to S3 finishes |
| `emr_instances_tab.png` | The **Instances** tab of the EMR cluster detail page, showing every node's instance type (all at most 16 GB RAM) | While the cluster that runs the final notebooks is up |
