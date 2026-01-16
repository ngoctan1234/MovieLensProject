############################################
# MovieLens Rating Prediction - Full Script
# Original Capstone Version
############################################

# ===============================
# STEP 1: Load libraries
# ===============================
if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)

set.seed(1)
options(timeout = 120)

# ===============================
# STEP 2: Download data
# ===============================
dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

# ===============================
# STEP 3: Unzip data
# ===============================
ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

# ===============================
# STEP 4: Load ratings
# ===============================
ratings <- as.data.frame(
  str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
  stringsAsFactors = FALSE
)

colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")

ratings <- ratings %>%
  mutate(
    userId = as.integer(userId),
    movieId = as.integer(movieId),
    rating = as.numeric(rating),
    timestamp = as.integer(timestamp)
  )

# ===============================
# STEP 5: Load movies
# ===============================
movies <- as.data.frame(
  str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
  stringsAsFactors = FALSE
)

colnames(movies) <- c("movieId", "title", "genres")

movies <- movies %>%
  mutate(movieId = as.integer(movieId))

# ===============================
# STEP 6: Create movielens
# ===============================
movielens <- left_join(ratings, movies, by = "movieId")


# ===============================
# STEP 3: Feature engineering
# ===============================

# Extract year from title
movielens <- movielens %>%
  mutate(year = str_extract(title, "\\(\\d{4}\\)")) %>%
  mutate(year = as.numeric(str_remove_all(year, "[()]")))

# Replace missing year
median_year <- median(movielens$year, na.rm = TRUE)
movielens$year[is.na(movielens$year)] <- median_year

# Use first genre only (simplification but effective)
movielens <- movielens %>%
  mutate(genre = str_split(genres, "\\|") %>% map_chr(1))

# ===============================
# STEP 4: Train / Validation split
# ===============================
index <- createDataPartition(movielens$rating, p = 0.9, list = FALSE)
train_set <- movielens[index, ]
temp <- movielens[-index, ]

validation <- temp %>%
  semi_join(train_set, by = "movieId") %>%
  semi_join(train_set, by = "userId")

removed <- anti_join(temp, validation)
train_set <- bind_rows(train_set, removed)

# ===============================
# STEP 5: Global average
# ===============================
mu <- mean(train_set$rating)

# ===============================
# STEP 6: Regularized bias estimation
# ===============================
lambda <- 5

# Movie bias
movie_bias <- train_set %>%
  group_by(movieId) %>%
  summarize(b_i = sum(rating - mu) / (n() + lambda))

# User bias
user_bias <- train_set %>%
  left_join(movie_bias, by = "movieId") %>%
  group_by(userId) %>%
  summarize(b_u = sum(rating - mu - b_i) / (n() + lambda))

# Genre bias
genre_bias <- train_set %>%
  left_join(movie_bias, by = "movieId") %>%
  left_join(user_bias, by = "userId") %>%
  group_by(genre) %>%
  summarize(b_g = sum(rating - mu - b_i - b_u) / (n() + lambda))

# Year bias
year_bias <- train_set %>%
  left_join(movie_bias, by = "movieId") %>%
  left_join(user_bias, by = "userId") %>%
  left_join(genre_bias, by = "genre") %>%
  group_by(year) %>%
  summarize(b_y = sum(rating - mu - b_i - b_u - b_g) / (n() + lambda))

# ===============================
# STEP 7: Prediction on validation
# ===============================
predictions <- validation %>%
  left_join(movie_bias, by = "movieId") %>%
  left_join(user_bias, by = "userId") %>%
  left_join(genre_bias, by = "genre") %>%
  left_join(year_bias, by = "year") %>%
  mutate(pred = mu +
           coalesce(b_i, 0) +
           coalesce(b_u, 0) +
           coalesce(b_g, 0) +
           coalesce(b_y, 0))

# ===============================
# STEP 8: RMSE evaluation
# ===============================
rmse <- RMSE(predictions$pred, predictions$rating)
rmse

############################################
# END OF SCRIPT
############################################









