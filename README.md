# Bird Call Denoising and ID

## Overview
This program is able to take an input mp3 file with a recording of a bird's audio, and use eigenvector decomposition to denoise the audio, before using convolutions to compare it to a set of dowloaded calls. The program currently has song, calls, and alarm samples for Northern Mockingbirds, Killdeer, and American Robins.

## Installation and Running

## Parameters and Assumptions
A framing window of 20 ms with 75% overlap is used, with the constant k = 25 used for the Single Value Decompositions (SVD). A band-pass filter is also present to discard all frequencies below 500 Hz, as further denoising (however, this value would potentially have to change depending on certain bird species, such as mourning doves or different species of owls). Amplitude envelope smoothing occurs over a 15 ms window, discarding leading or trailing samples quieter than 15% of the chirp with the highest volume. Stereo recordings are decoded to mono (single-channel), and the audio is scaled into decimal values from -1.0 to 1.0. Additionally, each MP3 is resampled in order to match the sampling rate of an iPhone.

## Validation
The main function checks energy normalization, ensuring that the audio is centered at zero and that the total energy has been correctly scaled to 1.0, to help account for potential volume differences between audio clips. It also correlates this value against itself, verifying that identical signals will have a maximum cross-correlation peak of 100% similarity. 

## Outputs
The quantitative validation results are printed, along with the similarity scores (%) of the input audio file with all 9 samples, with the most similar match identified separately. The top 5 matches are also saved as a horizontal bar chart to illustrate the difference, and to demonstrate where the program is less confident about a specific identification. 

## Sources
Bird reference audios were take from Xeno-Canto (https://xeno-canto.org), with the identification number (unique to each call) being recorded in the file name. The package mini audio was created by Irmen de Jong (https://github.com/irmen/pyminiaudio).
