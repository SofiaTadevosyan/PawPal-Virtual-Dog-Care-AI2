# n8n setup

Import `PawPal_n8n_Workflow.json` into your own n8n instance. The three nodes are:

`Receive care summary` → `Validate and format` → `Return care report`.

Run **Execute workflow** for a one-time test, copy the **test webhook URL** from the first node, paste it in PawPal's **AI assistant & n8n** tab, generate a care summary, then click **Send summary to n8n**. Verify the response and node executions. The test webhook is normally available only while n8n is listening; using it afterward may produce 404.

Do not hardcode private URLs or credentials in the repository. The workflow file contains no authentication secrets.

**Note:** The JSON is provided as an n8n import template, not a verified cloud deployment. Confirm imported node parameters match your n8n version, and test in your own instance.
