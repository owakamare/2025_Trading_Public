# Set up
- Make sure you have the `credentials.json` file locally. The json object within the file should be:
  ```json
  {
    "TEAMNAME" : "<TEAMNAME>",
    "PASSWORD" : "<PASSWORD>"
  }
  ```

# Getting started with fairs estimation
- Configurations of the methods used to estimate fairs from stream data are located under `config/fair_config.json`
- To collect fair data, execute the command `python example_bot.py`. You should see the string `Successfully written fairs to local` consistently in the shell.
- After a file `fair` is created in your current directory, you can run the blocks in `analytics.ipynb` to view visualization of fairs.
