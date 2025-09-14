library(dplyr)
library(mongolite)
library(dotenv)

load_dot_env('./transit/.env')

mongo_uri = Sys.getenv('MONGO_URL')

trips <- read.csv('./transit/generate/output/denver_trips.csv')

mongo <- mongo(
    collection = 'trips',
    db= 'test',
    url = mongo_uri
)

mongo$insert(trips)