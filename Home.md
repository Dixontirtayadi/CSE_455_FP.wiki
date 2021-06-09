# CSE 455 Computer Vision Spring 2021 Final Project
Name: Dixon Tirtayadi (dixontir)

Video Presentation Link: https://youtu.be/8xJnucQalvs

For the final project, I will be doing the classification of 555 species of birds [(Kaggle Competition)](https://www.kaggle.com/c/birds21sp/). 
Code that I used is available in this github.

All of the code that I ran to train the network will run on Google Colab. Note that since Google Colab has GPU limits, I created multiple accounts (9 new ones in total....) to be able to train and experiments with the networks that I chose. Note that many of the code will come from the PyTorch tutorial, the bulk of the time that I spent on this project is researching around networks and thinking about how I choose the networks, experimenting with different networks and parameters, etc. I wrote a code for grabbing a validation set and testing the validation accuracy. There are also other codes that I need to make like downloading the dataset to the right location, plotting, changing the classification layer, etc.

# Getting the dataset

The dataset that I will use is the one in the Kaggle Competition. First, we will need to mount the Google Drive and download the dataset their since Google Colab only has limited disk space. However, even if Google Colab has tons of disk space, mounting a Google Drive and storing the dataset there will make us not redownload the dataset every time we start a notebook. My first decision on the dataset is about making a validation set. At first I choose to split the training set 90:10 and make a validation set. However, I split the training set inside the runtime instead of outside making the validation set change every time I need to rerun the data loading. During this time, I also realized that I will not be testing that much, although one thing that I can do is for every epoch, also test on validation set and store the accuracy on the checkpoints. However, I finally choose not to make a validation set because I believe that the submission on Kaggle can act as the validation set (even though it is a subset of the test set). The Kaggle submission rules is really lenient allowing us to submit 5 times in 24 hours. Training the network takes hours so I am sure that I will not surpass the allowed submission in 24 hours period. This also makes me have more training data and hopefully it makes the network better.

Now, we need to get our data to a Data Loader, there are many experiments that I did for this projecf in particular. I first started with 128x128 images but quickly find that my accuracy is maxed out at below 80%. I moved to a bigger images (224x224 and 256x256) and it lets me to do a better accuracy up to 83.5%. All of the image sizes will be taken using a random crop after being resized to a similar size, I looked around at different padding mode but ultimately decide to use edge (the last pixels will be used for padding) as I don't have time to experiments with different padding. I also think that difference in padding mode will not affect the performance that much. I did a normal random horizontal flipping 50% of the time. I also experimented with  normalizing the dataset into mean=[0.485, 0.456, 0.406] and std=[0.229, 0.224, 0.225] for each channels. Interestingly, the dataset performs worse than the one without normalization, although I only tried it for one training each and many non deterministic aspects exists when training a network. Nevertheless, I did not normalize again for the rest of the experiments. Using a bigger images would also mean that we need more memory and I did encounter Colab having our of memory, forcing me to use smaller batch size. 

# Choosing networks

There is multiple networks that I tried experimenting on which I will explain in more detail below. Note that no training will be done from scratch but instead I did transfer learning using networks pretrained on ImageNet dataset. Also, I was under the impression that a deeper networks would always meant that the network will perform better at the cost of longer training time and computation. However, that was not the case, we cannot simply make the network deeper to perform better. All of the accuracy that I am giving will be in terms of the public score in Kaggle. 

First, I tried testing using resnet just to make sure that I have everything setup. ResNet is one of the most popular network as it introduce a way to solve gradient vanishing problem in deep networks. Many other CNNs are built using residual networks after ResNet. Since there is residual connection, ResNet variants can go really deep with 100+ layers without the same risk of gradient vanishing. After that, I moved to ResNext which is a variant of ResNet with grouped convolutions to decrease computations in the convolutions step. In particular, I use ResNeXt-101-32x8d which means that it is a modification of resnet 101, but with grouped convolutions with 32 groups and width 8d. Below is the picture on difference of resnet and resnext on the 50 layer variants.

![](https://homes.cs.washington.edu/~dixontir/resnext.png)

The next networks that I try is DenseNet201 which is a variant of resnet also. But having much more dense residual connection (connection with all of the layers). This makes it the gradient will be really strong since it goes to every layer. 

![](https://homes.cs.washington.edu/~dixontir/DenseNet.png)

# Training and experimenting with networks

Since we will be using these pretrained networks and do a transfer learning, we need to change the output to match our 555. Each networks have a different way of changing the last fully connected output but mostly I print out the parameters, see the connected output in_features, and replace it with the nn.Linear with the same in_features but 555 output features. With all of the networks, I will be using a scheduler for the learning rate which will lower the learning rate. I will be monitoring the loss and when the loss have reached a point where it does not really decrease, I lower the learning rate. We will see the same trend that by lowering the learning rate we see a drop in loss. 

The first networks that I trained on was the resnext101. After training it on he 128x128 images, it reached around 76% accuracy. Here is loss plot:

![](https://homes.cs.washington.edu/~dixontir/ResNext128.png)

I realized that I might be able to improve this with using 256x256 images. 

![](https://homes.cs.washington.edu/~dixontir/ResNext256.png)

For the densenet, I immediately use 256x256 images as it should perform better. Here is the densenet figure on the training loss when trained on 13 epoch.

![](https://homes.cs.washington.edu/~dixontir/Dense%206%2013.png)

The densenet and resnext performs really close to each other. ResNext achieve an accuracy of 83.5% and DenseNet achieve 84.8%. Interestingly, I tried working with batch size of 8 and image size of 356x356 which I think could make the network perform better as the images are bigger. However, it is not the case since it performs 80% using DenseNet201 which is worse than the 84.8% trained on 256x256. I don't really know the exact reason why this is happening, one reason might be because of the smaller batch size, the networks are taking step in more noisy directions which leads to worse performance. Thus, I decided to use the DenseNet201 that was trained on 256x256 images for my networks. We can see from the loss figure that it is pretty much decreasing at a really low pace right now. I believe that we need to trained this for much longer epoch to make it even better. Another experiments that I did was changing the batch size mid training. When I change the batch size to 8 from 16, on the same exact set and same exact image size, I got a higher loss than before. Below are the graph: 

![](https://homes.cs.washington.edu/~dixontir/Chaning%20Batch%20Size.png)

Testing on Kaggle, the model achieve a public score of 84.4%, which is down from the 84.8%, but it might be because of the subset it picked.  

# Overall

This project allows me to learn the amount of time needed to research and make neural networks. I was only doing transfer learning with pretrained networks and it took me a really long time to experiments. I imagine that making a networks from scratch can be much more tiring since they never know when the accuracy will maxed out while training. I think that doing more neural networks helped developed the intuition on what generally works and what does not. Even doing a relatively short (~14 days of researching and training testing) project helped to develop my intuition about how to train CNN and helped to avoid some mistakes that I did in the future. Neural networks are also a non convex functions so it is really interesting to me that randomization will theoretically can have a huge effects on the local minima but seems to not really affect neural networks that much with a some clever random initialization (which I think pytorch by default does). 

Before I even started training, I spent a long time thinking about what I am going to do since the time it took to train those networks are a lot. Even something as small as a batch size can effects the training a lot when paired with learning rate. And sometimes there are some decisions that leads to worse model. For example, I tried increasing the image size to 356x356 which I was expecting to increase the performance but it did not. Ultimately, this project are much more of a "have fun" project where we try to classify birds. I don't believe that the model that we trained can be necessarily transferred and fine tuned to other dataset like ImageNet dataset. The ImageNet dataset is vast in types of objects and thus can act like a really good feature extractor. 

This was actually my first Kaggle Competition and it seems to be really interesting. I kind of get the general idea of how kaggle competition works and I am looking forward to joining other in the future. I believe that I might need to use my own gpu because timing out on Google Colab and having to create new accounts is really painful.

### Reference
[ResNet Paper](https://arxiv.org/abs/1512.03385)

[Quick Info of Resnet and its variants](https://towardsdatascience.com/an-overview-of-resnet-and-its-variants-5281e2f56035)

[ResNext Paper](https://arxiv.org/abs/1611.05431)

[DenseNet Review](https://towardsdatascience.com/review-densenet-image-classification-b6631a8ef803)

[DenseNet Paper](https://arxiv.org/abs/1608.06993)
