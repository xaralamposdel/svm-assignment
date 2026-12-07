
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader, TensorDataset, random_split
from funcs import unpickle, get_score
from sklearn.decomposition import PCA
from mlp_hinge import MLP_Hinge
import matplotlib.pyplot as plt
import torch.optim as optim
from sklearn import svm
import torch.nn as nn
import numpy as np
import torch
import time
import copy

def main():

    # Load CIFAR-10 batches
    print("Loading CIFAR-10 data...")
    data_batch_1 = unpickle("data/data_batch_1")
    data_batch_2 = unpickle("data/data_batch_2")
    data_batch_3 = unpickle("data/data_batch_3")
    data_batch_4 = unpickle("data/data_batch_4")
    data_batch_5 = unpickle("data/data_batch_5")
    data_test_batch = unpickle("data/test_batch")

    # Prepare numpy arrays
    print("Preparing data...")
    X_train = np.concatenate([
        data_batch_1[b"data"], data_batch_2[b"data"], data_batch_3[b"data"],
        data_batch_4[b"data"], data_batch_5[b"data"]
    ])
    y_train = np.concatenate([
        data_batch_1[b"labels"], data_batch_2[b"labels"], data_batch_3[b"labels"],
        data_batch_4[b"labels"], data_batch_5[b"labels"]
    ])

    X_test = data_test_batch[b"data"]
    y_test = data_test_batch[b"labels"]

    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    # Train and Validation Split
    full_train = TensorDataset(X_train, y_train)
    val_size = int(0.2 * len(full_train))
    train_size = len(full_train) - val_size
    train_subset, val_subset = random_split(full_train, [train_size, val_size])

    # Extract tensors
    X_train = torch.stack([full_train[i][0] for i in train_subset.indices])
    y_train = torch.stack([full_train[i][1] for i in train_subset.indices])

    X_val = torch.stack([full_train[i][0] for i in val_subset.indices])
    y_val = torch.stack([full_train[i][1] for i in val_subset.indices])

    # (N, 3072) -> (N, 3, 1024)
    X_train_view = X_train.view(-1, 3, 1024)

    mean = X_train_view.mean(dim=(0, 2)) # (Mean_R, Mean_G, Mean_B)
    std  = X_train_view.std(dim=(0, 2)) # (Std_R, Std_G, Std_B)

    # (1, 3072): (Mean_R repeated 1024 times, Mean_G repeated 1024 times, Mean_B repeated 1024 times)
    mean_vec = mean.view(1, 3, 1).repeat(1, 1, 1024).view(1, -1) 
    std_vec  = std.view(1, 3, 1).repeat(1, 1, 1024).view(1, -1)

    # Apply normalization
    X_train = (X_train - mean_vec) / std_vec
    X_val   = (X_val - mean_vec)   / std_vec
    X_test  = (X_test - mean_vec)  / std_vec

    # PCA
    start_time = time.time()
    pca = PCA(n_components=0.90)
    pca.fit(X_train)
    X_train_pca = pca.transform(X_train) # 3072 -> ~100
    X_val_pca   = pca.transform(X_val)   # 3072 -> ~100
    X_test_pca  = pca.transform(X_test)  # 3072 -> ~100
    end_time = time.time()
    print(f"PCA fitting and transformation time: {end_time - start_time} seconds")

    print("Data preparation completed. PCA Components:", pca.n_components_)
    print("Uncomment the section you want for appropriate model training and evaluation.")

    # MLP
    '''
    X_train_pca = torch.tensor(X_train_pca, dtype=torch.float32)
    X_val_pca   = torch.tensor(X_val_pca, dtype=torch.float32)
    X_test_pca  = torch.tensor(X_test_pca, dtype=torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128
    train_dataset = TensorDataset(X_train_pca, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    input_dim = X_train_pca.shape[1] 
    output_dim = 10                  
    hidden_dims = [256, 512, 1024]
    learning_rates = [0.01, 0.001]
    weight_decays = [0, 1e-4]
    batch_size = 128
    epochs = 20
    best_val_score = -1
    best_model_state = None
    best_params = {}

    print(f"Starting training for {epochs} epochs in device: {device}...")
    start_train = time.time()
    
    for h_dim in hidden_dims:
        for lr in learning_rates:
            for wd in weight_decays:
                print(f"Training with Hidden: {h_dim}, LR: {lr}, WD: {wd}")
                
                train_dataset = TensorDataset(X_train_pca, y_train)
                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                
                input_dim = X_train_pca.shape[1]
                output_dim = 10 
                model = MLP_Hinge(input_dim, h_dim, output_dim).to(device)
                criterion = nn.MultiMarginLoss(margin=1.0)
                optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
                model.train()

                for epoch in range(epochs):
                    for inputs, labels in train_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        optimizer.zero_grad()
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        loss.backward()
                        optimizer.step()
                
                val_score = get_score(model, X_val_pca, y_val, device)
                print(f"Validation Score: {val_score}")
                
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_model_state = copy.deepcopy(model.state_dict()) # store temporary best model weights
                    best_params = {'hidden_dim': h_dim, 'lr': lr, 'weight_decay': wd}

    end_train = time.time()
    print(f"\nGrid Search Completed in {end_train - start_train:.2f} seconds")
    print(f"Best Params found: {best_params}")

    final_model = MLP_Hinge(input_dim, best_params['hidden_dim'], output_dim).to(device)
    final_model.load_state_dict(best_model_state) # load best model weights to avoid retraining

    final_model.eval()
    train_score = get_score(final_model, X_train_pca, y_train, device)
    val_score = get_score(final_model, X_val_pca, y_val, device)
    test_score = get_score(final_model, X_test_pca, y_test, device)
    print("Final Model Performance:")
    print("Train Score:", train_score)
    print("Validation Score:", val_score)
    print("Test Score:", test_score)
    '''

    # BEST MODEL EVALUATION
    '''
    print("Training and Testing best SVC...")
    clf = svm.SVC(kernel='rbf', C=2, gamma=0.0007)
    clf.fit(X_train_pca, y_train)
    train_score = clf.score(X_train_pca, y_train)
    val_score = clf.score(X_val_pca, y_val)
    test_score = clf.score(X_test_pca, y_test)
    print("Final Model Performance:")
    print("Train Score:", train_score)
    print("Validation Score:", val_score)
    print("Test Score:", test_score)

    # Accuracy per class
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck']
    test_preds = clf.predict(X_test_pca)
    test_labels = y_test

    print("\nAccuracy ανά κατηγορία:")
    class_correct = [0.] * len(classes)
    class_total = [0.] * len(classes)

    for label, pred in zip(test_labels, test_preds):
        if label == pred:
            class_correct[label] += 1
        class_total[label] += 1

    for i in range(len(classes)):
        if class_total[i] > 0:
            accuracy = 100 * class_correct[i] / class_total[i]
            print(f"{classes[i]:>10}: {accuracy:.2f}%")
        else:
            print(f"{classes[i]:>10}: N/A (no samples)")

    # Confusion Matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(test_labels, test_preds))
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(test_labels, test_preds, target_names=classes))
    '''

    # RBF SVM fine-tuning
    '''
    print("Training RBF SVM classifiers...")
    C_values = [0.8, 0.9, 2, 5] # around C=1
    gamma_values = [0.0002, 0.0005, 0.0007] # around gamma=0.000367

    max_val_score = 0.0
    best_C = None
    best_gamma = None
    best_model = None

    start_time = time.time()
    for gamma in gamma_values:
        for C in C_values:
            print(f"Training SVM with gamma={gamma}, C={C}")
            start_time_loop = time.time()
            clf = svm.SVC(kernel='rbf', C=C, gamma=gamma)
            clf.fit(X_train_pca, y_train)
            end_time_loop = time.time()
            val_score = clf.score(X_val_pca, y_val)
            print(f"Validation Score with gamma={gamma}, C={C}: {val_score} and time taken {end_time_loop - start_time_loop} seconds")
            if val_score > max_val_score:
                max_val_score = val_score
                best_C = C
                best_gamma = gamma
                best_model = clf
    end_time = time.time()
    print(f"Hyperparameter tuning completed in {end_time - start_time} seconds")
    print("Best gamma:", best_gamma)
    print("Best C:", best_C)
    print("Best Validation Score:", max_val_score)
    print("Testing best model...")

    # Test SVM classifier
    clf = best_model
    start_time = time.time()
    train_score = clf.score(X_train_pca, y_train)
    test_score = clf.score(X_test_pca, y_test)
    end_time = time.time()
    print(f"Testing completed in {end_time - start_time} seconds")
    print("Train Score:", train_score)
    print("Validation Score:", max_val_score)
    print("Test Score:", test_score)
    '''

    # SIGMOID SVM fine-tuning
    '''
    print("Training Sigmoid SVM classifiers...")
    coef0_values = [0, 1]
    C_values = [0.01, 0.1, 1, 10]

    max_val_score = 0.0
    best_C = None
    best_r = None
    best_model = None

    start_time = time.time()
    for r in coef0_values:
        for C in C_values:
            print(f"Training SVM with r={r}, C={C}")
            start_time_loop = time.time()
            clf = svm.SVC(kernel='sigmoid', coef0=r, C=C, gamma='scale')
            clf.fit(X_train_pca, y_train)
            end_time_loop = time.time()
            val_score = clf.score(X_val_pca, y_val)
            print(f"Validation Score with r={r}, C={C}: {val_score} and time taken {end_time_loop - start_time_loop} seconds")
            if val_score > max_val_score:
                max_val_score = val_score
                best_C = C
                best_r = r
                best_model = clf
    end_time = time.time()
    print(f"Hyperparameter tuning completed in {end_time - start_time} seconds")
    print("Best r:", best_r)
    print("Best C:", best_C)
    print("Best Validation Score:", max_val_score)
    print("Testing best model...")

    # Test SVM classifier
    clf = best_model
    start_time = time.time()
    train_score = clf.score(X_train_pca, y_train)
    test_score = clf.score(X_test_pca, y_test)
    end_time = time.time()
    print(f"Testing completed in {end_time - start_time} seconds")
    print("Train Score:", train_score)
    print("Validation Score:", max_val_score)
    print("Test Score:", test_score)
    '''

    # POLYNOMIAL SVM fine-tuning
    '''    
    print("Training Polynomial SVM classifiers...")
    degrees = [2, 3]
    coef0_values = [0, 1]

    max_val_score = 0.0
    best_C = None
    best_degree = None
    best_r = None
    best_model = None

    start_time = time.time()
    for d in degrees:
        if d == 2:
            C_values = [0.001, 0.01, 0.1, 1, 10]
        else:
            C_values = [0.0005, 0.001, 0.01, 0.1, 1]
            
        for r in coef0_values:
            for C in C_values:
                print(f"Training SVM with degree={d}, r={r}, C={C}")
                start_time_loop = time.time()
                clf = svm.SVC(kernel='poly', degree=d, coef0=r, C=C, gamma='scale')
                clf.fit(X_train_pca, y_train)
                end_time_loop = time.time()
                val_score = clf.score(X_val_pca, y_val)
                print(f"Validation Score with degree={d}, r={r}, C={C}: {val_score} and time taken {end_time_loop - start_time_loop} seconds")
                if val_score > max_val_score:
                    max_val_score = val_score
                    best_C = C
                    best_degree = d
                    best_r = r
                    best_model = clf
    end_time = time.time()
    print(f"Hyperparameter tuning completed in {end_time - start_time} seconds")
    print("Best degree:", best_degree)
    print("Best r:", best_r)
    print("Best C:", best_C)
    print("Best Validation Score:", max_val_score)
    print("Testing best model...")

    # Test SVM classifier
    clf = best_model
    start_time = time.time()
    train_score = clf.score(X_train_pca, y_train)
    test_score = clf.score(X_test_pca, y_test)
    end_time = time.time()
    print(f"Testing completed in {end_time - start_time} seconds")
    print("Train Score:", train_score)
    print("Validation Score:", max_val_score)
    print("Test Score:", test_score)
    '''

    # LINEAR SVC fine-tuning
    '''
    print("Training Linear SVM classifiers...")
    C_values = [0.001, 0.01, 0.1, 1, 10]

    max_val_score = 0.0
    best_C = None
    best_model = None

    start_time = time.time()
    for C in C_values:
        print("Training SVM with C =", C)
        start_time_loop = time.time()
        clf = svm.LinearSVC(C=C, max_iter=10000, dual=False)
        clf.fit(X_train_pca, y_train)
        end_time_loop = time.time()
        val_score = clf.score(X_val_pca, y_val)
        print(f"Validation Score with C={C}: {val_score} and time taken {end_time_loop - start_time_loop} seconds")
        if val_score > max_val_score:
            max_val_score = val_score
            best_C = C
            best_model = clf
    end_time = time.time()
    print(f"Hyperparameter tuning completed in {end_time - start_time} seconds")
    print("Best C:", best_C)
    print("Best Validation Score:", max_val_score)
    print("Testing best model...")

    # Test SVM classifier
    clf = best_model
    start_time = time.time()
    train_score = clf.score(X_train_pca, y_train)
    test_score = clf.score(X_test_pca, y_test)
    end_time = time.time()
    print(f"Testing completed in {end_time - start_time} seconds")
    print("Train Score:", train_score)
    print("Validation Score:", max_val_score)
    print("Test Score:", test_score)
    '''

    # KNN AND NC
    '''
    # KNN1 Classifier
    print('---------------------------------')
    print('KNN1 Classifier')

    # Initialize the KNN1 classifier
    knn1 = KNeighborsClassifier(n_neighbors=1)

    # Train the KNN1 classifier
    start = time.time()
    knn1.fit(X_train, y_train)
    end = time.time()
    train_time = end - start
    print(f"Training Time: {train_time} seconds")

    # Train score for the KNN1 classifier
    start = time.time()
    train_score = knn1.score(X_train, y_train)
    end = time.time()
    trainscore_time = end - start
    print(f"Train Score Calculation Time: {trainscore_time} seconds")

    # Test score for the KNN1 classifier
    start = time.time()
    test_score = knn1.score(X_test, y_test)
    end = time.time()
    testscore_time = end - start
    print(f"Test Score Calculation Time: {testscore_time} seconds")

    # Print scores for the KNN1 classifier
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print('---------------------------------')




    # KNN3 Classifier
    print('---------------------------------')
    print('KNN3 Classifier')

    # Initialize the KNN3 classifier
    knn3 = KNeighborsClassifier(n_neighbors=3)

    # Train the KNN3 classifier
    start = time.time()
    knn3.fit(X_train, y_train)
    end = time.time()
    train_time = end - start
    print(f"Training Time: {train_time} seconds")

    # Train score for the KNN3 classifier
    start = time.time()
    train_score = knn3.score(X_train, y_train)
    end = time.time()
    trainscore_time = end - start
    print(f"Train Score Calculation Time: {trainscore_time} seconds")

    # Test score for the KNN3 classifier
    start = time.time()
    test_score = knn3.score(X_test, y_test)
    end = time.time()
    testscore_time = end - start
    print(f"Test Score Calculation Time: {testscore_time} seconds")

    # Print scores for the KNN3 classifier
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print('---------------------------------')



    # NC Classifier
    print('---------------------------------')
    print('NC Classifier')

    # Initialize the NC classifier
    nc = NearestCentroid()

    # Train the NC classifier
    start = time.time()
    nc.fit(X_train, y_train)
    end = time.time()
    train_time = end - start
    print(f"Training Time: {train_time} seconds")

    # Train score for the NC classifier
    start = time.time()
    train_score = nc.score(X_train, y_train)
    end = time.time()
    trainscore_time = end - start
    print(f"Train Score Calculation Time: {trainscore_time} seconds")

    # Test score for the NC classifier
    start = time.time()
    test_score = nc.score(X_test, y_test)
    end = time.time()
    testscore_time = end - start
    print(f"Test Score Calculation Time: {testscore_time} seconds")

    # Print scores for the NC classifier
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print('---------------------------------')




    # Calculate and display the mean image for the 'cat' category
    X_train2 = np.concatenate([b[b'data'] for b in [data_batch_1, data_batch_2, data_batch_3, data_batch_4, data_batch_5, data_test_batch]])
    y_train2 = np.concatenate([b[b'labels'] for b in [data_batch_1, data_batch_2, data_batch_3, data_batch_4, data_batch_5, data_test_batch]])
    cat_images = X_train2[np.array(y_train2) == 3]
    cat_mean = np.mean(cat_images, axis=0)
    cat_mean_image = cat_mean.reshape(3, 32, 32).transpose(1, 2, 0) / 255.0
    plt.imshow(cat_mean_image)
    plt.title("Μέση εικόνα για την κατηγορία 'cat'")
    plt.axis('off')
    plt.savefig("mean_cat.png", bbox_inches='tight', pad_inches=0)
    plt.show()
    '''

main()